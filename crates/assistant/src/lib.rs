//! The in-app AI assistant's model loop, without any UI.
//!
//! A [`Provider`] names where the model runs: a local server that speaks the OpenAI-style chat API
//! (Ollama, LM Studio, llama.cpp's server), or a cloud API (Anthropic's Messages API, or any
//! OpenAI-style service) with the user's own key. [`run_turn`] sends the conversation and the app's
//! [`ToolSpec`]s, runs each tool call the model makes through a [`ToolHost`], and repeats until the
//! model answers without calling a tool, the step limit is reached or the user stops it.
//!
//! The conversation is kept provider-neutral ([`Msg`]) so the user can switch providers mid-chat.

pub mod anthropic;
pub mod http;
pub mod openai;

use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use http::{Http, UreqHttp};

/// Which wire format a provider speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ProviderKind {
    /// An OpenAI-style `/chat/completions` server: Ollama, LM Studio, llama.cpp, OpenAI, OpenRouter.
    #[default]
    OpenAi,
    /// Anthropic's Messages API.
    Anthropic,
}

/// Where the model runs and how to reach it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Provider {
    pub kind: ProviderKind,
    /// The API root: `http://localhost:11434/v1` for Ollama, `https://api.anthropic.com` for Anthropic.
    pub base_url: String,
    pub model: String,
    /// Sent as a bearer token (OpenAI-style) or `x-api-key` (Anthropic). Local servers need none.
    #[serde(skip)]
    pub api_key: Option<String>,
    /// Whether the model reads images: screenshots are sent to it only then.
    pub vision: bool,
    /// Most output tokens per reply.
    pub max_tokens: u32,
}

impl Default for Provider {
    fn default() -> Self {
        Provider::local_ollama()
    }
}

impl Provider {
    pub fn local_ollama() -> Self {
        Provider {
            kind: ProviderKind::OpenAi,
            base_url: "http://localhost:11434/v1".into(),
            model: "qwen3".into(),
            api_key: None,
            vision: false,
            max_tokens: 4096,
        }
    }
    pub fn local_lm_studio() -> Self {
        Provider { base_url: "http://localhost:1234/v1".into(), model: String::new(), ..Provider::local_ollama() }
    }
    pub fn anthropic() -> Self {
        Provider {
            kind: ProviderKind::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: "claude-sonnet-5-5".into(),
            api_key: None,
            vision: true,
            max_tokens: 8192,
        }
    }
    pub fn openai() -> Self {
        Provider {
            kind: ProviderKind::OpenAi,
            base_url: "https://api.openai.com/v1".into(),
            model: String::new(),
            api_key: None,
            vision: true,
            max_tokens: 8192,
        }
    }
    /// Whether this provider runs on this computer (its address is loopback).
    pub fn is_local(&self) -> bool {
        let rest = self.base_url.split("://").nth(1).unwrap_or(&self.base_url);
        let host = rest.split(['/', ':']).next().unwrap_or("");
        matches!(host, "localhost" | "127.0.0.1" | "[::1]" | "::1")
    }
}

/// One tool the model may call: the app's name for it, what it does and its JSON Schema.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

/// What a tool call returned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolOutput {
    pub text: String,
    /// A PNG the model should look at (a screenshot or rendered frame), base64.
    pub png_base64: Option<String>,
    pub is_error: bool,
}

impl ToolOutput {
    pub fn text(text: impl Into<String>) -> Self {
        ToolOutput { text: text.into(), ..Default::default() }
    }
    pub fn error(text: impl Into<String>) -> Self {
        ToolOutput { text: text.into(), png_base64: None, is_error: true }
    }
}

/// Runs the app's tools for the model. Called on the assistant's worker thread.
pub trait ToolHost {
    fn call(&mut self, name: &str, args: &Value) -> ToolOutput;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    ToolUse { id: String, name: String, args: Value },
    ToolResult { id: String, name: String, output: ToolOutput },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Msg {
    pub role: Role,
    pub parts: Vec<Part>,
}

impl Msg {
    pub fn user(text: impl Into<String>) -> Self {
        Msg { role: Role::User, parts: vec![Part::Text(text.into())] }
    }
}

/// What the model said in one reply.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    pub text: String,
    pub tool_calls: Vec<(String, String, Value)>,
}

/// Progress of a turn, for the panel's transcript.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Text(String),
    ToolCall {
        name: String,
        args: Value,
    },
    ToolResult {
        name: String,
        ok: bool,
        summary: String,
    },
    /// The model was asked again after its tool calls (step `n` of the turn).
    Step(usize),
}

/// The longest tool text sent back to the model; the rest is cut with a note.
pub const MAX_TOOL_TEXT: usize = 24_000;

/// Only the newest screenshots are sent again with each request; older ones become a note, so a
/// long session does not resend every picture it took.
pub const KEEP_IMAGES: usize = 2;

/// Ask the model once with `history`.
pub fn ask(http: &dyn Http, provider: &Provider, system: &str, tools: &[ToolSpec], history: &[Msg]) -> Result<Reply, String> {
    match provider.kind {
        ProviderKind::Anthropic => anthropic::ask(http, provider, system, tools, history),
        ProviderKind::OpenAi => openai::ask(http, provider, system, tools, history),
    }
}

/// What one turn is run with: where to ask, the instructions and tools, and the step limit.
pub struct Setup<'a> {
    pub http: &'a dyn Http,
    pub provider: &'a Provider,
    pub system: &'a str,
    pub tools: &'a [ToolSpec],
    /// Most requests to the model in one turn.
    pub max_steps: usize,
}

/// Run one user turn: ask, run the tool calls, ask again, until the model answers without tools.
/// `history` already ends with the user's message; the model's replies and the tool results are
/// appended to it. Stops early (with an error) when `cancel` is set or after `max_steps` requests.
pub fn run_turn(
    setup: &Setup<'_>,
    host: &mut dyn ToolHost,
    history: &mut Vec<Msg>,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(Event),
) -> Result<(), String> {
    let Setup { http, provider, system, tools, max_steps } = *setup;
    for step in 0..max_steps {
        if cancel.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        if step > 0 {
            on_event(Event::Step(step + 1));
        }
        let reply = ask(http, provider, system, tools, history)?;
        let mut parts = Vec::new();
        if !reply.text.trim().is_empty() {
            on_event(Event::Text(reply.text.clone()));
            parts.push(Part::Text(reply.text));
        }
        if reply.tool_calls.is_empty() {
            history.push(Msg { role: Role::Assistant, parts });
            return Ok(());
        }
        for (id, name, args) in &reply.tool_calls {
            parts.push(Part::ToolUse { id: id.clone(), name: name.clone(), args: args.clone() });
        }
        history.push(Msg { role: Role::Assistant, parts });
        let mut results = Vec::new();
        for (id, name, args) in reply.tool_calls {
            let output = if cancel.load(Ordering::Relaxed) {
                ToolOutput::error("the user stopped the assistant before this ran")
            } else {
                on_event(Event::ToolCall { name: name.clone(), args: args.clone() });
                let mut out = host.call(&name, &args);
                out.text = clip(&out.text, MAX_TOOL_TEXT);
                on_event(Event::ToolResult { name: name.clone(), ok: !out.is_error, summary: clip(&out.text, 300) });
                out
            };
            results.push(Part::ToolResult { id, name, output });
        }
        history.push(Msg { role: Role::User, parts: results });
    }
    Err(format!("stopped after {max_steps} steps without a final answer; say \"continue\" to let it go on"))
}

/// `s` cut to at most `max` bytes on a character boundary, with a note of what was left out.
pub fn clip(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… [{} more bytes left out]", &s[..end], s.len() - end)
}

/// Indices (in `history`) of the tool results whose pictures are still sent: the newest [`KEEP_IMAGES`].
pub(crate) fn image_keepers(history: &[Msg]) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    for (m, msg) in history.iter().enumerate().rev() {
        for (p, part) in msg.parts.iter().enumerate().rev() {
            if let Part::ToolResult { output, .. } = part
                && output.png_base64.is_some()
                && found.len() < KEEP_IMAGES
            {
                found.push((m, p));
            }
        }
    }
    found
}

#[cfg(test)]
mod tests;
