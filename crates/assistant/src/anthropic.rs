//! Anthropic's Messages API.

use serde_json::{Value, json};

use crate::{Http, Msg, Part, Provider, Reply, Role, ToolSpec, image_keepers};

pub fn body(provider: &Provider, system: &str, tools: &[ToolSpec], history: &[Msg]) -> Value {
    let keep = image_keepers(history);
    let messages: Vec<Value> = history
        .iter()
        .enumerate()
        .map(|(m, msg)| {
            let content: Vec<Value> = msg.parts.iter().enumerate().map(|(p, part)| part_json(part, provider.vision && keep.contains(&(m, p)))).collect();
            json!({"role": if msg.role == Role::User { "user" } else { "assistant" }, "content": content})
        })
        .collect();
    let tools: Vec<Value> = tools.iter().map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.schema})).collect();
    json!({"model": provider.model, "max_tokens": provider.max_tokens, "system": system, "tools": tools, "messages": messages})
}

fn part_json(part: &Part, with_image: bool) -> Value {
    match part {
        Part::Text(t) => json!({"type": "text", "text": t}),
        Part::ToolUse { id, name, args } => json!({"type": "tool_use", "id": id, "name": name, "input": args}),
        Part::ToolResult { id, output, .. } => {
            let mut content = vec![json!({"type": "text", "text": if output.text.is_empty() { "done" } else { output.text.as_str() }})];
            match (&output.png_base64, with_image) {
                (Some(png), true) => content.push(json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}})),
                (Some(_), false) => content.push(json!({"type": "text", "text": "[an older picture was left out]"})),
                _ => {}
            }
            json!({"type": "tool_result", "tool_use_id": id, "content": content, "is_error": output.is_error})
        }
    }
}

pub fn parse(v: &Value) -> Result<Reply, String> {
    let blocks = v.get("content").and_then(Value::as_array).ok_or("the reply has no content")?;
    let mut reply = Reply::default();
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => reply.text.push_str(b.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("tool_use") => reply.tool_calls.push((
                b.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                b.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                b.get("input").cloned().unwrap_or(json!({})),
            )),
            _ => {}
        }
    }
    Ok(reply)
}

pub fn ask(http: &dyn Http, provider: &Provider, system: &str, tools: &[ToolSpec], history: &[Msg]) -> Result<Reply, String> {
    let url = format!("{}/v1/messages", provider.base_url.trim_end_matches('/').trim_end_matches("/v1"));
    let mut headers = vec![("anthropic-version", "2023-06-01".to_string())];
    match &provider.api_key {
        Some(k) if !k.is_empty() => headers.push(("x-api-key", k.clone())),
        _ => return Err("Anthropic needs an API key: add yours in the assistant's settings".into()),
    }
    parse(&http.post(&url, &headers, &body(provider, system, tools, history))?)
}
