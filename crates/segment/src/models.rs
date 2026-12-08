//! The released SAM 2.1 checkpoints: what they are, where they come from, whether one is on
//! disk, and (feature `download`) fetching one.

use std::path::{Path, PathBuf};

use crate::sam::Config;

/// A released checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    /// Roughly how big the download is, in megabytes.
    pub approx_mb: u32,
    pub config: fn() -> Config,
}

/// Meta's SAM 2.1 checkpoints (Apache-2.0), largest and most accurate last.
pub const MODELS: [ModelInfo; 4] = [
    ModelInfo {
        id: "sam2.1-tiny",
        name: "SAM 2.1 Tiny (fastest)",
        file: "sam2.1_hiera_tiny.pt",
        url: "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        approx_mb: 156,
        config: Config::tiny,
    },
    ModelInfo {
        id: "sam2.1-small",
        name: "SAM 2.1 Small",
        file: "sam2.1_hiera_small.pt",
        url: "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        approx_mb: 184,
        config: Config::small,
    },
    ModelInfo {
        id: "sam2.1-base-plus",
        name: "SAM 2.1 Base+",
        file: "sam2.1_hiera_base_plus.pt",
        url: "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        approx_mb: 324,
        config: Config::base_plus,
    },
    ModelInfo {
        id: "sam2.1-large",
        name: "SAM 2.1 Large (most accurate)",
        file: "sam2.1_hiera_large.pt",
        url: "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        approx_mb: 898,
        config: Config::large,
    },
];

pub const DEFAULT_MODEL: &str = "sam2.1-large";

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    MODELS.iter().find(|m| m.id == id)
}

/// Where a checkpoint lives under the models folder.
pub fn path(models_dir: &Path, m: &ModelInfo) -> PathBuf {
    models_dir.join("sam2").join(m.file)
}

/// Whether the checkpoint is on disk (a finished download: partial ones are `.part` files).
pub fn installed(models_dir: &Path, m: &ModelInfo) -> bool {
    std::fs::metadata(path(models_dir, m)).is_ok_and(|md| md.len() > 1_000_000)
}

/// Download a checkpoint into the models folder. `progress(done, total)` returns false to
/// cancel. The file is written as `.part` and renamed once whole; a file that doesn't read as a
/// SAM 2 checkpoint is removed again.
#[cfg(feature = "download")]
pub fn download(models_dir: &Path, m: &ModelInfo, progress: &mut dyn FnMut(u64, u64) -> bool) -> crate::Result<PathBuf> {
    use std::io::{Read, Write};

    use crate::Error;
    let dest = path(models_dir, m);
    if installed(models_dir, m) {
        return Ok(dest);
    }
    let dir = dest.parent().map(Path::to_path_buf).unwrap_or_else(|| models_dir.to_path_buf());
    std::fs::create_dir_all(&dir).map_err(|e| Error::Weights(format!("{}: {e}", dir.display())))?;
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .build()
        .into();
    let resp = agent.get(m.url).call().map_err(|e| Error::Weights(format!("{}: {e}", m.url)))?;
    let total = resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(u64::from(m.approx_mb) * 1_000_000);
    let mut body = resp.into_body();
    let mut reader = body.as_reader();
    let part = dir.join(format!("{}.part", m.file));
    let io = |e: std::io::Error| Error::Weights(format!("{}: {e}", part.display()));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&part).map_err(io)?);
    let mut buf = vec![0u8; 1 << 20];
    let mut got = 0u64;
    loop {
        let n = reader.read(&mut buf).map_err(|e| Error::Weights(format!("{}: {e}", m.url)))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(io)?;
        got += n as u64;
        if !progress(got, total) {
            drop(out);
            let _ = std::fs::remove_file(&part);
            return Err(Error::Input("download stopped".into()));
        }
    }
    out.flush().map_err(io)?;
    drop(out);
    // a whole checkpoint has the model's weights in it
    let ok = crate::Weights::from_pytorch_file(&part).is_ok_and(|w| w.contains("image_encoder.trunk.patch_embed.proj.weight"));
    if !ok {
        let _ = std::fs::remove_file(&part);
        return Err(Error::Weights(format!("{} did not download as a SAM 2 checkpoint ({got} bytes)", m.file)));
    }
    std::fs::rename(&part, &dest).map_err(|e| Error::Weights(format!("{}: {e}", dest.display())))?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_comes_from_meta_and_has_its_shape() {
        assert!(find(DEFAULT_MODEL).is_some());
        for m in MODELS {
            assert!(m.url.starts_with("https://dl.fbaipublicfiles.com/segment_anything_2/") && m.url.ends_with(m.file), "{}", m.id);
            assert_eq!((m.config)().image_size, 1024);
        }
    }
}
