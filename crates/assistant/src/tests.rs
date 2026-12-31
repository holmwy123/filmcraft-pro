use std::sync::Mutex;

use serde_json::json;

use super::*;

/// One request as the fake server saw it: url, headers, body.
type Sent = (String, Vec<(String, String)>, Value);

/// Answers with the scripted replies in order and keeps every request.
struct Script {
    replies: Mutex<Vec<Value>>,
    sent: Mutex<Vec<Sent>>,
}

impl Script {
    fn new(replies: Vec<Value>) -> Self {
        Script { replies: Mutex::new(replies.into_iter().rev().collect()), sent: Mutex::new(Vec::new()) }
    }
}

impl Http for Script {
    fn post(&self, url: &str, headers: &[(&str, String)], body: &Value) -> Result<Value, String> {
        self.sent.lock().unwrap().push((url.into(), headers.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect(), body.clone()));
        self.replies.lock().unwrap().pop().ok_or_else(|| "no more replies".to_string())
    }
}

#[derive(Default)]
struct Recorder {
    calls: Vec<(String, Value)>,
}

impl ToolHost for Recorder {
    fn call(&mut self, name: &str, args: &Value) -> ToolOutput {
        self.calls.push((name.into(), args.clone()));
        if name == "screenshot" { ToolOutput { text: "shot".into(), png_base64: Some("UE5H".into()), is_error: false } } else { ToolOutput::text("ran") }
    }
}

fn tools() -> Vec<ToolSpec> {
    vec![ToolSpec { name: "run_command".into(), description: "run".into(), schema: json!({"type": "object"}) }]
}

fn turn(provider: &Provider, http: &Script, host: &mut Recorder) -> (Result<(), String>, Vec<Msg>, Vec<Event>) {
    let mut history = vec![Msg::user("cut the clip")];
    let mut events = Vec::new();
    let tools = tools();
    let setup = Setup { http, provider, system: "sys", tools: &tools, max_steps: 8 };
    let r = run_turn(&setup, host, &mut history, &AtomicBool::new(false), &mut |e| events.push(e));
    (r, history, events)
}

/// A local OpenAI-style model's tool call runs through the host, its result goes back as a
/// `tool` message answering the call, and the turn ends on the plain answer.
#[test]
fn a_local_models_tool_calls_run_and_answer_back() {
    let http = Script::new(vec![
        json!({"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "function": {"name": "run_command", "arguments": "{\"id\":\"edit.razor\"}"}}]}}]}),
        // some local servers send the arguments as an object and no id
        json!({"choices": [{"message": {"content": null, "tool_calls": [{"function": {"name": "run_command", "arguments": {"id": "edit.undo"}}}]}}]}),
        json!({"choices": [{"message": {"content": "Cut it."}}]}),
    ]);
    let mut host = Recorder::default();
    let (r, history, events) = turn(&Provider::local_ollama(), &http, &mut host);
    assert_eq!(r, Ok(()));
    assert_eq!(host.calls, vec![("run_command".into(), json!({"id": "edit.razor"})), ("run_command".into(), json!({"id": "edit.undo"}))]);
    assert!(events.contains(&Event::Text("Cut it.".into())));
    let sent = http.sent.lock().unwrap();
    assert!(sent[0].1.is_empty(), "a local server gets no key");
    let second = &sent[1].2["messages"];
    let tool_msg = second.as_array().unwrap().iter().find(|m| m["role"] == "tool").unwrap();
    assert_eq!(tool_msg["tool_call_id"], "c1");
    let third = &sent[2].2["messages"];
    assert!(third.as_array().unwrap().iter().any(|m| m["tool_call_id"] == "call_0"), "a missing call id is filled in");
    assert_eq!(history.last().unwrap().role, Role::Assistant);
}

/// Anthropic gets its key, tool results as `tool_result` blocks with the screenshot as an image,
/// and the system prompt outside the messages.
#[test]
fn anthropic_gets_tool_results_with_pictures() {
    let http = Script::new(vec![
        json!({"content": [{"type": "text", "text": "Looking."}, {"type": "tool_use", "id": "t1", "name": "screenshot", "input": {}}]}),
        json!({"content": [{"type": "text", "text": "Done."}]}),
    ]);
    let mut host = Recorder::default();
    let p = Provider { api_key: Some("k".into()), ..Provider::anthropic() };
    let (r, _, _) = turn(&p, &http, &mut host);
    assert_eq!(r, Ok(()));
    let sent = http.sent.lock().unwrap();
    assert!(sent[0].0.ends_with("/v1/messages"));
    assert!(sent[0].1.contains(&("x-api-key".into(), "k".into())));
    assert_eq!(sent[1].2["system"], "sys");
    let result = &sent[1].2["messages"][2]["content"][0];
    assert_eq!(result["type"], "tool_result");
    assert_eq!(result["tool_use_id"], "t1");
    assert!(result["content"].as_array().unwrap().iter().any(|c| c["type"] == "image"));
}

/// Old screenshots are not resent; a model without image input gets a note instead of pictures.
#[test]
fn only_the_newest_pictures_are_sent() {
    let shot = |id: &str| Part::ToolResult {
        id: id.into(),
        name: "screenshot".into(),
        output: ToolOutput { text: "s".into(), png_base64: Some("UE5H".into()), is_error: false },
    };
    let call = |id: &str| Part::ToolUse { id: id.into(), name: "screenshot".into(), args: json!({}) };
    let mut history = vec![Msg::user("go")];
    for i in 0..4 {
        history.push(Msg { role: Role::Assistant, parts: vec![call(&i.to_string())] });
        history.push(Msg { role: Role::User, parts: vec![shot(&i.to_string())] });
    }
    let vision = Provider { vision: true, ..Provider::local_ollama() };
    let body = openai::body(&vision, "s", &[], &history).to_string();
    assert_eq!(body.matches("data:image/png").count(), KEEP_IMAGES);
    assert!(body.contains("older picture"));
    let blind = openai::body(&Provider::local_ollama(), "s", &[], &history).to_string();
    assert!(!blind.contains("data:image/png") && blind.contains("without image input"));
    let a = anthropic::body(&Provider::anthropic(), "s", &[], &history).to_string();
    assert_eq!(a.matches("\"image\"").count(), KEEP_IMAGES);
}

/// A cloud provider without a key, and a model that never stops calling tools, end the turn with
/// a message instead of looping.
#[test]
fn a_turn_stops_with_a_reason() {
    let http = Script::new(Vec::new());
    let mut host = Recorder::default();
    let (r, _, _) = turn(&Provider::anthropic(), &http, &mut host);
    assert!(r.unwrap_err().contains("API key"));
    let (r, _, _) = turn(&Provider { model: "x".into(), ..Provider::openai() }, &http, &mut host);
    assert!(r.unwrap_err().contains("API key"));

    let call = json!({"choices": [{"message": {"tool_calls": [{"id": "c", "function": {"name": "run_command", "arguments": "{}"}}]}}]});
    let http = Script::new(vec![call; 8]);
    let (r, _, _) = turn(&Provider::local_ollama(), &http, &mut host);
    assert!(r.unwrap_err().contains("continue"));

    let stop = AtomicBool::new(true);
    let mut history = vec![Msg::user("x")];
    let p = Provider::local_ollama();
    let r = run_turn(&Setup { http: &http, provider: &p, system: "s", tools: &[], max_steps: 8 }, &mut host, &mut history, &stop, &mut |_| {});
    assert_eq!(r, Err("stopped".into()));
}

#[test]
fn local_addresses_and_error_text() {
    assert!(Provider::local_ollama().is_local());
    assert!(Provider { base_url: "http://127.0.0.1:8080/v1".into(), ..Provider::default() }.is_local());
    assert!(!Provider::openai().is_local());
    let e = http::explain_status(401, r#"{"error":{"message":"bad key"}}"#);
    assert!(e.contains("bad key") && e.contains("API key"));
    assert!(clip(&"é".repeat(10), 5).starts_with("éé"));
}
