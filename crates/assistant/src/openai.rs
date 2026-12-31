//! The OpenAI-style chat completions API, which Ollama, LM Studio, llama.cpp's server, OpenAI and
//! OpenRouter all speak.

use serde_json::{Value, json};

use crate::{Http, Msg, Part, Provider, Reply, Role, ToolSpec, image_keepers};

pub fn body(provider: &Provider, system: &str, tools: &[ToolSpec], history: &[Msg]) -> Value {
    let keep = image_keepers(history);
    let mut messages = vec![json!({"role": "system", "content": system})];
    for (m, msg) in history.iter().enumerate() {
        match msg.role {
            Role::Assistant => {
                let text: String = msg.parts.iter().filter_map(|p| if let Part::Text(t) = p { Some(t.as_str()) } else { None }).collect::<Vec<_>>().join("\n");
                let calls: Vec<Value> = msg
                    .parts
                    .iter()
                    .filter_map(|p| match p {
                        Part::ToolUse { id, name, args } => {
                            Some(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args.to_string()}}))
                        }
                        _ => None,
                    })
                    .collect();
                let mut a = json!({"role": "assistant", "content": text});
                if !calls.is_empty() {
                    a["tool_calls"] = Value::Array(calls);
                }
                messages.push(a);
            }
            Role::User => user_messages(provider, msg, m, &keep, &mut messages),
        }
    }
    let tools: Vec<Value> =
        tools.iter().map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}})).collect();
    json!({"model": provider.model, "max_tokens": provider.max_tokens, "messages": messages, "tools": tools, "stream": false})
}

/// A user message, or the tool results that answer the model's calls: each result is its own
/// `tool` message, and pictures follow in one user message (tool messages carry text only).
fn user_messages(provider: &Provider, msg: &Msg, m: usize, keep: &[(usize, usize)], out: &mut Vec<Value>) {
    let mut pictures = Vec::new();
    for (p, part) in msg.parts.iter().enumerate() {
        match part {
            Part::Text(t) => out.push(json!({"role": "user", "content": t})),
            Part::ToolResult { id, name, output } => {
                let mut text = if output.text.is_empty() { "done".to_string() } else { output.text.clone() };
                if output.is_error {
                    text = format!("error: {text}");
                }
                if output.png_base64.is_some() {
                    if !provider.vision {
                        text.push_str("\n[a picture was made, but this model is set up without image input]");
                    } else if !keep.contains(&(m, p)) {
                        text.push_str("\n[an older picture was left out]");
                    }
                }
                out.push(json!({"role": "tool", "tool_call_id": id, "name": name, "content": text}));
                if let (Some(png), true) = (&output.png_base64, provider.vision && keep.contains(&(m, p))) {
                    pictures.push(json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}}));
                }
            }
            Part::ToolUse { .. } => {}
        }
    }
    if !pictures.is_empty() {
        let mut content = vec![json!({"type": "text", "text": "The picture(s) from the tool call(s) above."})];
        content.extend(pictures);
        out.push(json!({"role": "user", "content": content}));
    }
}

pub fn parse(v: &Value) -> Result<Reply, String> {
    let msg = v.pointer("/choices/0/message").ok_or("the reply has no message")?;
    let mut reply = Reply { text: msg.get("content").and_then(Value::as_str).unwrap_or("").to_string(), tool_calls: Vec::new() };
    for (i, c) in msg.get("tool_calls").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let f = c.get("function").unwrap_or(c);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("").to_string();
        // most servers send the arguments as a JSON string; some local ones send the object
        let args = match f.get("arguments") {
            Some(Value::String(s)) if s.trim().is_empty() => json!({}),
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({"_unparsed": s})),
            Some(v) => v.clone(),
            None => json!({}),
        };
        let id = c.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("call_{i}"));
        reply.tool_calls.push((id, name, args));
    }
    Ok(reply)
}

pub fn ask(http: &dyn Http, provider: &Provider, system: &str, tools: &[ToolSpec], history: &[Msg]) -> Result<Reply, String> {
    let url = format!("{}/chat/completions", provider.base_url.trim_end_matches('/'));
    let mut headers = Vec::new();
    if let Some(k) = provider.api_key.as_ref().filter(|k| !k.is_empty()) {
        headers.push(("Authorization", format!("Bearer {k}")));
    } else if !provider.is_local() {
        return Err("this cloud provider needs an API key: add yours in the assistant's settings".into());
    }
    if provider.model.trim().is_empty() {
        return Err("choose a model in the assistant's settings".into());
    }
    parse(&http.post(&url, &headers, &body(provider, system, tools, history))?)
}
