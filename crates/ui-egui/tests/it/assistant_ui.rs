//! The Assistant panel runs a local model's tool calls on the app and asks before writing files.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{Receiver, Sender, channel};

use egui_kittest::Harness;
use filmcraft_engine::Session;
use filmcraft_ui_egui::FilmcraftApp;
use filmcraft_ui_egui::assistant::Line;
use filmcraft_ui_egui::control::ControlRequest;
use serde_json::{Value, json};

/// A local OpenAI-style server answering with `replies` in order; each request body arrives on the
/// returned receiver.
fn fake_model(replies: Vec<Value>) -> (String, Receiver<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for reply in replies {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let _ = tx.send(serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null));
            let text = reply.to_string();
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
        }
    });
    (url, rx)
}

fn call(id: &str, command: &str) -> Value {
    json!({"choices": [{"message": {"content": "", "tool_calls": [{"id": id, "type": "function", "function": {"name": "run_command", "arguments": json!({"id": command}).to_string()}}]}}]})
}

struct Driver {
    harness: Harness<'static, FilmcraftApp>,
    tx: Sender<ControlRequest>,
}

impl Driver {
    fn new() -> Self {
        let mut session = Session::default();
        session.execute("file.openDemoProject", json!({})).expect("demo project");
        let (tx, rx) = channel();
        let app = FilmcraftApp::new(session).with_control(rx);
        let harness = Harness::builder().with_size(egui::vec2(1600.0, 980.0)).with_step_dt(1.0 / 60.0).with_max_steps(10_000).build_eframe(move |cc| {
            filmcraft_ui_egui::framework::install_headless(&cc.egui_ctx);
            app
        });
        let mut d = Driver { harness, tx };
        d.harness.step();
        d
    }

    fn ok(&mut self, method: &str, params: Value) -> Value {
        let (request, reply) = ControlRequest::new(method, params.clone());
        self.tx.send(request).unwrap();
        for _ in 0..600 {
            self.harness.step();
            if let Ok(v) = reply.try_recv() {
                assert_eq!(v["ok"], true, "{method} {params}: {v}");
                return v["result"].clone();
            }
        }
        panic!("no reply to {method}");
    }

    fn markers(&mut self) -> usize {
        self.ok("engine.execute", json!({"command": "sequence.inspect"}))["markers"].as_array().map_or(0, Vec::len)
    }

    /// Step until `done` holds for the app, waiting for the worker thread between frames.
    fn until(&mut self, what: &str, done: impl Fn(&FilmcraftApp) -> bool) {
        for _ in 0..1000 {
            self.harness.step();
            if done(self.harness.state()) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("timed out waiting for {what}: {:?}", self.harness.state().assistant.lines);
    }
}

#[test]
fn a_local_model_edits_and_asks_before_saving() {
    let (url, requests) =
        fake_model(vec![call("c1", "markers.add"), call("c2", "file.save"), json!({"choices": [{"message": {"content": "Added a marker; I did not save."}}]})]);
    let mut d = Driver::new();
    d.ok("ui.menu.invoke", json!({"id": "window.panel.Assistant"}));
    let before = d.markers();
    {
        let app = d.harness.state_mut();
        app.session.prefs.assistant.provider = "local".into();
        app.session.prefs.assistant.base_url = url;
        app.session.prefs.assistant.model = "test".into();
    }
    let ctx = d.harness.ctx.clone();
    let prefs = d.harness.state().session.prefs.assistant.clone();
    d.harness.state_mut().assistant.send("add a marker".into(), &prefs, &ctx);

    d.until("the approval", |app| app.assistant.approval.is_some());
    assert_eq!(d.markers(), before + 1, "the model's first call ran on the sequence");
    let deny = d.ok("ui.elements", json!({"prefix": "assistant.deny"}));
    assert_eq!(deny.as_array().map(Vec::len), Some(1), "the approval offers Don't allow: {deny}");
    d.ok("ui.click", json!({"id": "assistant.deny"}));
    d.until("the answer", |app| !app.assistant.busy());

    let lines = d.harness.state().assistant.lines.clone();
    assert!(lines.contains(&Line::Reply("Added a marker; I did not save.".into())), "{lines:?}");
    assert!(lines.iter().any(|l| matches!(l, Line::Tool { ok: Some(false), detail, .. } if detail.starts_with("file.save"))), "{lines:?}");
    let sent: Vec<Value> = requests.try_iter().collect();
    assert_eq!(sent.len(), 3);
    assert!(sent[0]["tools"].as_array().is_some_and(|t| t.iter().any(|t| t["function"]["name"] == "find_commands")));
    let last = sent[2]["messages"].to_string();
    assert!(last.contains("did not allow"), "the refusal went back to the model: {last}");
    assert_eq!(d.ok("ui.elements", json!({"prefix": "assistant.line."})).as_array().map(Vec::len), Some(lines.len()), "every line is an element");
}
