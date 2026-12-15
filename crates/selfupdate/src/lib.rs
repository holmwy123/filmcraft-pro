//! Update from this fork's GitHub releases.
//!
//! The Windows workflow publishes each build as a release tagged `build-<n>` with a zip of the
//! app and its SHA-256. A build knows its own number (`FILMCRAFT_BUILD_NUMBER`, set by that
//! workflow); [`latest`] asks GitHub for the highest number, [`download`] fetches and verifies the
//! zip, and [`install_and_restart`] checks the zip's hash, puts its files in place from inside the
//! running app and starts the new build. Windows lets a running program's files be renamed though
//! not overwritten, so each old file is renamed to `*.old` first and the new one moved in; on any
//! failure every file is put back. The `*.old` files go at the next start ([`clean_old`]).
//! (An earlier version handed the swap to a hidden PowerShell script after the app closed; when
//! that script was stopped, nothing said so and the update never happened.)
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

/// Checks a downloaded zip against its published SHA-256 (lowercase hex); none published, no check.
pub fn verify(zip: &Path, sha256: Option<&str>) -> Result<(), String> {
    use sha2::Digest;
    let Some(want) = sha256 else { return Ok(()) };
    let mut f = std::fs::File::open(zip).map_err(|e| format!("{}: {e}", zip.display()))?;
    let mut h = sha2::Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("{}: {e}", zip.display()))?;
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got.eq_ignore_ascii_case(want) { Ok(()) } else { Err("The downloaded update does not match its published hash.".into()) }
}

/// The name an old file is moved aside to: `<name>.old`, or `<name>.<n>.old` when an earlier one
/// is still there and cannot be removed (a program from the last update that is still running).
fn old_name(target: &Path) -> PathBuf {
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let first = target.with_file_name(format!("{name}.old"));
    if !first.exists() || std::fs::remove_file(&first).is_ok() {
        return first;
    }
    (1..1000).map(|n| target.with_file_name(format!("{name}.{n}.old"))).find(|p| !p.exists()).unwrap_or(first)
}

/// Puts back what [`install_files`] had moved, newest first.
fn roll_back(moved: &[(PathBuf, Option<PathBuf>)]) {
    for (target, old) in moved.iter().rev() {
        let _ = std::fs::remove_file(target);
        if let Some(old) = old {
            let _ = std::fs::rename(old, target);
        }
    }
}

/// Unpacks the files of `zip` that sit beside its `exe_name` (the program) and puts them over
/// `install_dir`, each old file renamed to `*.old` first. Either every file is new afterwards or,
/// on an error, every file is as it was. Returns how many files were put in place.
pub fn install_files(zip: &Path, install_dir: &Path, exe_name: &str) -> Result<usize, String> {
    let io = |what: &Path, e: std::io::Error| format!("{}: {e}", what.display());
    let file = std::fs::File::open(zip).map_err(|e| io(zip, e))?;
    let mut ar = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", zip.display()))?;
    // the folder in the zip that holds the program
    let mut root = None;
    for i in 0..ar.len() {
        let entry = ar.by_index(i).map_err(|e| e.to_string())?;
        if let Some(p) = entry.enclosed_name()
            && p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(exe_name))
        {
            root = Some(p.parent().map(Path::to_path_buf).unwrap_or_default());
            break;
        }
    }
    let root = root.ok_or_else(|| format!("The update has no {exe_name} in it."))?;
    // unpack beside the install (same drive, so the moves below are renames)
    let staging = install_dir.join(".update-staging");
    let _ = std::fs::remove_dir_all(&staging);
    let mut files = Vec::new();
    for i in 0..ar.len() {
        let mut entry = ar.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name().and_then(|p| p.strip_prefix(&root).ok().map(Path::to_path_buf)) else { continue };
        if entry.is_dir() || rel.as_os_str().is_empty() {
            continue;
        }
        let out = staging.join(&rel);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
        }
        let mut f = std::fs::File::create(&out).map_err(|e| io(&out, e))?;
        std::io::copy(&mut entry, &mut f).map_err(|e| io(&out, e))?;
        files.push(rel);
    }
    let mut moved: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for rel in &files {
        let target = install_dir.join(rel);
        let step = (|| -> Result<Option<PathBuf>, String> {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
            }
            let old = if target.exists() {
                let old = old_name(&target);
                std::fs::rename(&target, &old).map_err(|e| io(&target, e))?;
                Some(old)
            } else {
                None
            };
            if let Err(e) = std::fs::rename(staging.join(rel), &target) {
                if let Some(old) = &old {
                    let _ = std::fs::rename(old, &target);
                }
                return Err(io(&target, e));
            }
            Ok(old)
        })();
        match step {
            Ok(old) => moved.push((target, old)),
            Err(e) => {
                roll_back(&moved);
                let _ = std::fs::remove_dir_all(&staging);
                return Err(e);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&staging);
    Ok(files.len())
}

/// Removes the `*.old` files an update left in `install_dir` (best effort: one still in use stays
/// for the next start), and a staging folder an interrupted update left.
pub fn clean_old(install_dir: &Path) {
    let _ = std::fs::remove_dir_all(install_dir.join(".update-staging"));
    let mut dirs = vec![install_dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "old") {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

/// Checks the zip, puts the new build's files in place and starts it. The caller then closes the
/// app. Windows only (other systems get an error and nothing changes).
pub fn install_and_restart(zip: &Path, sha256: Option<&str>, exe: &Path) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        let _ = (zip, sha256, exe);
        Err("installing updates is only built for Windows".into())
    }
    #[cfg(windows)]
    {
        verify(zip, sha256)?;
        let dir = exe.parent().ok_or("the program has no folder")?;
        let name = exe.file_name().and_then(|n| n.to_str()).ok_or("the program has no name")?;
        install_files(zip, dir, name)?;
        let _ = std::fs::remove_file(zip);
        std::process::Command::new(exe)
            .current_dir(dir)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("The update is installed, but the new build did not start: {e}"))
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

    fn zip_of(files: &[(&str, &str)]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, body) in files {
            w.start_file(*name, zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored)).unwrap();
            w.write_all(body.as_bytes()).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("selfupdate-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn read(p: &Path) -> String {
        std::fs::read_to_string(p).unwrap()
    }

    /// The new build's files replace the old ones, which wait beside them as `*.old` until the next
    /// start clears them; a file only the old build had stays.
    #[test]
    fn an_update_puts_the_new_files_in_place() {
        let d = scratch("ok");
        let app = d.join("app");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::write(app.join("filmcraft.exe"), "old").unwrap();
        std::fs::write(app.join("keep.txt"), "mine").unwrap();
        let zip = d.join("u.zip");
        std::fs::write(&zip, zip_of(&[("filmcraft.exe", "new"), ("filmcraft-cli.exe", "cli"), ("docs/NOTICE", "n")])).unwrap();
        assert_eq!(install_files(&zip, &app, "filmcraft.exe").unwrap(), 3);
        assert_eq!(read(&app.join("filmcraft.exe")), "new");
        assert_eq!(read(&app.join("docs/NOTICE")), "n");
        assert_eq!(read(&app.join("keep.txt")), "mine");
        assert_eq!(read(&app.join("filmcraft.exe.old")), "old");
        clean_old(&app);
        assert!(!app.join("filmcraft.exe.old").exists() && !app.join(".update-staging").exists());
        // a zip with the program in a folder of its own works the same
        std::fs::write(&zip, zip_of(&[("dist/filmcraft.exe", "newer")])).unwrap();
        install_files(&zip, &app, "filmcraft.exe").unwrap();
        assert_eq!(read(&app.join("filmcraft.exe")), "newer");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A zip without the program, or one whose files cannot all be put in place, leaves every
    /// file as it was.
    #[test]
    fn a_failed_update_changes_nothing() {
        let d = scratch("fail");
        let app = d.join("app");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::write(app.join("filmcraft.exe"), "old").unwrap();
        std::fs::write(app.join("data"), "a file where the update wants a folder").unwrap();
        let zip = d.join("u.zip");
        std::fs::write(&zip, zip_of(&[("other.exe", "x")])).unwrap();
        assert!(install_files(&zip, &app, "filmcraft.exe").is_err());
        std::fs::write(&zip, zip_of(&[("filmcraft.exe", "new"), ("data/x", "y")])).unwrap();
        assert!(install_files(&zip, &app, "filmcraft.exe").is_err());
        assert_eq!(read(&app.join("filmcraft.exe")), "old", "put back");
        assert!(!app.join("filmcraft.exe.old").exists());
        assert!(app.join("data").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_zip_that_does_not_match_its_hash_is_refused() {
        let d = scratch("hash");
        let zip = d.join("u.zip");
        std::fs::write(&zip, b"abc").unwrap();
        // SHA-256 of "abc"
        let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify(&zip, Some(good)).is_ok());
        assert!(verify(&zip, Some(&"0".repeat(64))).is_err());
        assert!(verify(&zip, None).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }
}
