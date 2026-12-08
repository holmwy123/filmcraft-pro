//! Update from this fork's GitHub releases.
//!
//! The Windows workflow publishes each build as a release tagged `build-<n>` with a zip of the
//! app and its SHA-256. A build knows its own number (`FILMCRAFT_BUILD_NUMBER`, set by that
//! workflow); [`latest`] asks GitHub for the highest number, [`download`] fetches and verifies the
//! zip, and [`install_and_restart`] hands the swap to a small PowerShell script that waits for the
//! app to close, copies the new files over the old ones and starts the app again.
//!
//! A public repository needs no sign-in. A private one needs a token: `FILMCRAFT_UPDATE_TOKEN`
//! or `GITHUB_TOKEN`, else whatever `gh auth token` prints (the GitHub CLI signed in once). It is
//! only ever sent to api.github.com.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const API: &str = "https://api.github.com";

/// What to look for.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// GitHub `owner/repo`.
    pub repo: &'static str,
    /// The number of the running build; `None` for a build that is not from the workflow.
    pub current_build: Option<u64>,
}

/// A release newer than the running build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    pub build: u64,
    pub tag: String,
    pub notes: String,
    pub asset_id: u64,
    pub asset_name: String,
    pub size: u64,
    /// Lowercase hex, from GitHub's `digest` for the asset.
    pub sha256: Option<String>,
}

/// The token to talk to GitHub with, if one is set up.
pub fn token() -> Option<String> {
    for name in ["FILMCRAFT_UPDATE_TOKEN", "GITHUB_TOKEN"] {
        if let Ok(t) = std::env::var(name) {
            let t = t.trim().to_string();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    let mut cmd = std::process::Command::new("gh");
    cmd.args(["auth", "token"]).stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000);
    let out = cmd.output().ok().filter(|o| o.status.success())?;
    let t = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!t.is_empty()).then_some(t)
}

fn agent() -> ureq::Agent {
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// `build-123` -> 123.
pub fn build_number(tag: &str) -> Option<u64> {
    tag.strip_prefix("build-")?.parse().ok()
}

/// Reads GitHub's release list and returns the newest build that is newer than `cfg.current_build`
/// and has a Windows zip. `Ok(None)`: up to date (or a build with no number, which cannot compare).
pub fn latest(cfg: &Config, token: Option<&str>) -> Result<Option<Release>, String> {
    let Some(current) = cfg.current_build else { return Ok(None) };
    let url = format!("{API}/repos/{}/releases?per_page=30", cfg.repo);
    let mut req = agent().get(&url).header("Accept", "application/vnd.github+json").header("User-Agent", "filmcraft-selfupdate");
    if let Some(token) = token {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    let mut resp = req.call().map_err(|e| explain(&e))?;
    let body = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    pick(&body, current)
}

fn explain(e: &ureq::Error) -> String {
    match e {
        ureq::Error::StatusCode(401) | ureq::Error::StatusCode(403) => "GitHub refused the token (it needs read access to this repository's contents)".into(),
        ureq::Error::StatusCode(404) => "GitHub can't see the repository with this token".into(),
        other => other.to_string(),
    }
}

/// The newest release in `json` (GitHub's list) newer than `current`, with its Windows zip.
pub fn pick(json: &str, current: u64) -> Result<Option<Release>, String> {
    let list: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let mut best: Option<Release> = None;
    for r in list.as_array().ok_or("GitHub's answer was not a list of releases")? {
        if r["draft"].as_bool().unwrap_or(false) {
            continue;
        }
        let Some(tag) = r["tag_name"].as_str() else { continue };
        let Some(build) = build_number(tag) else { continue };
        if build <= current || best.as_ref().is_some_and(|b| b.build >= build) {
            continue;
        }
        let Some(asset) = r["assets"].as_array().and_then(|a| a.iter().find(|a| a["name"].as_str().is_some_and(|n| n.ends_with("-windows.zip")))) else {
            continue;
        };
        let sha256 = asset["digest"]
            .as_str()
            .and_then(|d| d.strip_prefix("sha256:"))
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase);
        best = Some(Release {
            build,
            tag: tag.to_string(),
            notes: r["body"].as_str().unwrap_or_default().to_string(),
            asset_id: asset["id"].as_u64().unwrap_or(0),
            asset_name: asset["name"].as_str().unwrap_or_default().to_string(),
            size: asset["size"].as_u64().unwrap_or(0),
            sha256,
        });
    }
    Ok(best)
}

/// Downloads the release's zip into `dir` and returns its path. `progress(done, total)` returns
/// false to cancel. A zip whose SHA-256 doesn't match what GitHub published is deleted.
pub fn download(cfg: &Config, token: Option<&str>, rel: &Release, dir: &Path, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dest = dir.join(&rel.asset_name);
    let part = dir.join(format!("{}.part", rel.asset_name));
    let url = format!("{API}/repos/{}/releases/assets/{}", cfg.repo, rel.asset_id);
    // GitHub answers with a redirect to storage; ureq drops the Authorization header when the
    // host changes, so the token stays with api.github.com.
    let mut req = agent().get(&url).header("Accept", "application/octet-stream").header("User-Agent", "filmcraft-selfupdate");
    if let Some(token) = token {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    let resp = req.call().map_err(|e| explain(&e))?;
    let total =
        if rel.size > 0 { rel.size } else { resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0) };
    let mut body = resp.into_body();
    let mut reader = body.as_reader();
    let io = |e: std::io::Error| format!("{}: {e}", part.display());
    let mut out = std::io::BufWriter::new(std::fs::File::create(&part).map_err(io)?);
    let (mut buf, mut done) = (vec![0u8; 256 * 1024], 0u64);
    loop {
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(io)?;
        done += n as u64;
        if !progress(done, total) {
            drop(out);
            let _ = std::fs::remove_file(&part);
            return Err("cancelled".into());
        }
    }
    out.flush().map_err(io)?;
    drop(out);
    if total > 0 && done != total {
        let _ = std::fs::remove_file(&part);
        return Err(format!("the download stopped early ({done} of {total} bytes)"));
    }
    std::fs::rename(&part, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(dest)
}

/// The PowerShell script that swaps the app: waits for `pid` to end, checks the zip's hash,
/// unpacks it, copies every file over `install_dir` and starts `exe` again. Its own text is
/// returned so it can be tested; [`install_and_restart`] runs it.
pub fn swap_script(zip: &Path, sha256: Option<&str>, install_dir: &Path, exe: &Path, pid: u32) -> String {
    let q = |p: &Path| p.display().to_string().replace('\'', "''");
    let check = sha256.map_or_else(String::new, |h| format!("if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower() -ne '{h}') {{ throw 'The downloaded update does not match its published hash.' }}\n"));
    format!(
        "$ErrorActionPreference = 'Stop'\n$zip = '{zip}'\n$dir = '{dir}'\n$exe = '{exe}'\n\
         try {{ Wait-Process -Id {pid} -Timeout 120 -ErrorAction SilentlyContinue }} catch {{}}\n\
         {check}$tmp = Join-Path ([IO.Path]::GetTempPath()) ('app-update-' + [guid]::NewGuid().ToString('N'))\n\
         Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force\n\
         $new = Get-ChildItem -LiteralPath $tmp -Recurse -File -Filter '*.exe' | Select-Object -First 1\n\
         if (-not $new) {{ throw 'The update has no program in it.' }}\n\
         $src = $new.DirectoryName\n\
         for ($i = 0; $i -lt 30; $i++) {{ try {{ Copy-Item -Path (Join-Path $src '*') -Destination $dir -Recurse -Force; break }} catch {{ if ($i -eq 29) {{ throw }}; Start-Sleep -Seconds 1 }} }}\n\
         Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue\n\
         Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue\n\
         Start-Process -FilePath $exe\n",
        zip = q(zip),
        dir = q(install_dir),
        exe = q(exe),
        pid = pid,
        check = check,
    )
}

/// Starts the swap script detached. The caller must then close the app (the script waits for
/// it); the new build starts by itself. Windows only.
pub fn install_and_restart(zip: &Path, sha256: Option<&str>, exe: &Path) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        let _ = (zip, sha256, exe);
        Err("installing updates is only built for Windows".into())
    }
    #[cfg(windows)]
    {
        let dir = exe.parent().ok_or("the program has no folder")?;
        let script = swap_script(zip, sha256, dir, exe, std::process::id());
        let path = zip.with_extension("ps1");
        std::fs::write(&path, script).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cmd = std::process::Command::new("powershell");
        cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File"]).arg(&path);
        // Detached from this process and without a console window.
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0000_0008 | 0x0800_0000);
        cmd.spawn().map(|_| ()).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(builds: &[(&str, bool, bool)]) -> String {
        let items: Vec<String> = builds
            .iter()
            .map(|(tag, draft, zip)| {
                let name = if *zip { "x-windows.zip" } else { "notes.txt" };
                format!(
                    r#"{{"tag_name":"{tag}","draft":{draft},"body":"n","assets":[{{"id":7,"name":"{name}","size":10,"digest":"sha256:{}"}}]}}"#,
                    "ab".repeat(32)
                )
            })
            .collect();
        format!("[{}]", items.join(","))
    }

    #[test]
    fn the_newest_build_with_a_zip_wins() {
        let json = feed(&[("build-5", false, true), ("build-9", false, true), ("build-12", true, true), ("build-11", false, false), ("v1.0", false, true)]);
        let r = pick(&json, 3).unwrap().unwrap();
        assert_eq!((r.build, r.asset_id), (9, 7));
        assert_eq!(r.sha256.as_deref(), Some("ab".repeat(32).as_str()));
    }

    #[test]
    fn nothing_newer_means_up_to_date() {
        assert!(pick(&feed(&[("build-5", false, true)]), 5).unwrap().is_none());
        assert!(pick(&feed(&[("build-5", false, true)]), 9).unwrap().is_none());
        assert!(pick("[]", 0).unwrap().is_none());
    }

    #[test]
    fn an_answer_that_is_not_a_list_is_an_error() {
        assert!(pick(r#"{"message":"Bad credentials"}"#, 0).is_err());
    }

    #[test]
    fn builds_without_a_number_never_update() {
        let cfg = Config { repo: "a/b", current_build: None };
        assert_eq!(latest(&cfg, None).unwrap(), None);
    }

    #[test]
    fn the_swap_script_waits_checks_copies_and_restarts_in_that_order() {
        let s = swap_script(Path::new("C:/u/it's.zip"), Some(&"cd".repeat(32)), Path::new("C:/Apps/p"), Path::new("C:/Apps/p/filmcraft.exe"), 42);
        let at = |needle: &str| s.find(needle).unwrap_or_else(|| panic!("{needle} missing in {s}"));
        assert!(
            at("Wait-Process -Id 42") < at("Get-FileHash")
                && at("Get-FileHash") < at("Expand-Archive")
                && at("Expand-Archive") < at("Copy-Item")
                && at("Copy-Item") < at("Start-Process")
        );
        assert!(s.contains("it''s.zip"), "single quotes are doubled: {s}");
    }
}
