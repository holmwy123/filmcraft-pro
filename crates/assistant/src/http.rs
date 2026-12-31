//! The HTTPS client the providers post through; tests swap in a fake.

use std::time::Duration;

use serde_json::Value;

/// Posts JSON and returns the JSON reply (or a readable error).
pub trait Http: Sync {
    fn post(&self, url: &str, headers: &[(&str, String)], body: &Value) -> Result<Value, String>;
}

/// ureq with rustls and the platform's certificate store, as the updater uses.
pub struct UreqHttp {
    agent: ureq::Agent,
}

impl Default for UreqHttp {
    fn default() -> Self {
        let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
        let agent = ureq::Agent::config_builder()
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::Rustls)
                    .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                    .unversioned_rustls_crypto_provider(provider)
                    .build(),
            )
            .timeout_connect(Some(Duration::from_secs(20)))
            // a local model on a busy machine can take minutes for one reply
            .timeout_recv_response(Some(Duration::from_secs(600)))
            .http_status_as_error(false)
            .build()
            .into();
        UreqHttp { agent }
    }
}

impl Http for UreqHttp {
    fn post(&self, url: &str, headers: &[(&str, String)], body: &Value) -> Result<Value, String> {
        let mut req = self.agent.post(url).header("Content-Type", "application/json");
        for (k, v) in headers {
            req = req.header(*k, v.as_str());
        }
        let mut resp = req.send_json(body).map_err(|e| explain_transport(url, &e))?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().with_config().limit(64 << 20).read_to_string().map_err(|e| format!("reading the reply from {url}: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(explain_status(status, &text));
        }
        serde_json::from_str(&text).map_err(|e| format!("the reply from {url} is not JSON ({e})"))
    }
}

fn explain_transport(url: &str, e: &ureq::Error) -> String {
    match e {
        ureq::Error::Io(io) if io.kind() == std::io::ErrorKind::ConnectionRefused => {
            format!("nothing is answering at {url}: start your local model server (Ollama, LM Studio, llama.cpp) or check the address")
        }
        ureq::Error::Timeout(_) => format!("{url} took too long to answer"),
        other => format!("could not reach {url}: {other}"),
    }
}

/// The provider's own error message when it sent one, with a hint for the common statuses.
pub(crate) fn explain_status(status: u16, body: &str) -> String {
    let detail = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.pointer("/error/message").or_else(|| v.get("error")).and_then(|m| m.as_str().map(str::to_string)))
        .unwrap_or_else(|| crate::clip(body.trim(), 400));
    let hint = match status {
        401 | 403 => " (check the API key)",
        404 => " (check the address and the model name)",
        429 => " (rate limited or out of credit; wait and try again)",
        _ => "",
    };
    format!("the model server answered {status}: {detail}{hint}")
}
