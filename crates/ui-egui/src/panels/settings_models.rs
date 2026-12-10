//! Settings ▸ AI Models: the models that run on this computer (the object-mask model and the speech
//! models), each with its size, where it comes from, whether it is downloaded, and Download / Delete
//! buttons. The page stores nothing: it runs `ai.downloadModel`, `ai.deleteModel`,
//! `transcript.downloadModel` and `transcript.deleteModel`. Automation ids are
//! `settings.aiModels.<kind>.<model id>.download` and `.delete`.

use egui::{RichText, Ui};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::theme::Tokens;

/// One model row: what the list shows and which commands act on it.
struct Row {
    kind: &'static str,
    id: String,
    name: String,
    detail: String,
    size: String,
    installed: bool,
    download: (&'static str, Value),
    delete: &'static str,
}

fn size_text(mb: f64) -> String {
    if mb >= 1000.0 { format!("{:.1} GB", mb / 1000.0) } else { format!("{mb:.0} MB") }
}

fn rows(app: &mut FilmcraftApp) -> (Vec<Row>, Option<String>) {
    let mut out = Vec::new();
    let masks = app.session.execute("ai.models", json!({})).unwrap_or_default();
    let selected = masks["selected"].as_str().unwrap_or_default().to_string();
    for m in masks["models"].as_array().into_iter().flatten() {
        let id = m["id"].as_str().unwrap_or_default().to_string();
        let default = if id == selected { format!(" — {}", crate::i18n::t("used for object masks")) } else { String::new() };
        out.push(Row {
            kind: "mask",
            name: m["name"].as_str().unwrap_or(&id).to_string(),
            detail: format!("{}{default}", m["license"].as_str().unwrap_or_default()),
            size: size_text(m["approxMb"].as_f64().unwrap_or(0.0)),
            installed: m["installed"] == json!(true),
            download: ("ai.downloadModel", json!({"model": id})),
            delete: "ai.deleteModel",
            id,
        });
    }
    let speech = app.session.execute("transcript.models", json!({})).unwrap_or_default();
    let default = speech["default"].as_str().unwrap_or_default().to_string();
    for m in speech["models"].as_array().into_iter().flatten() {
        let id = m["id"].as_str().unwrap_or_default().to_string();
        let tail = if id == default { format!(" — {}", crate::i18n::t("default for transcription")) } else { String::new() };
        out.push(Row {
            kind: "speech",
            name: m["name"].as_str().unwrap_or(&id).to_string(),
            detail: format!("{}{tail}", m["license"].as_str().unwrap_or_default()),
            size: size_text(m["size"].as_f64().unwrap_or(0.0) / 1_000_000.0),
            installed: m["installed"] == json!(true),
            download: ("transcript.downloadModel", json!({"model": id, "background": true})),
            delete: "transcript.deleteModel",
            id,
        });
    }
    (out, speech["dir"].as_str().map(str::to_string))
}

fn heading(ui: &mut Ui, t: &Tokens, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(crate::i18n::t(text)).strong().color(t.text));
}

/// The page body (the schema's `aiModels` custom row).
pub fn show(app: &mut FilmcraftApp, ui: &mut Ui) {
    let t = app.tokens;
    let (rows, dir) = rows(app);
    if rows.is_empty() {
        ui.label(RichText::new(tl!("No local models are available in this build.")).color(t.text_dim));
        return;
    }
    let mut last = "";
    for r in &rows {
        if r.kind != last {
            heading(ui, &t, if r.kind == "mask" { "Object masks" } else { "Transcription" });
            last = r.kind;
        }
        ui.horizontal(|ui| {
            ui.add_sized(egui::vec2(170.0, 20.0), egui::Label::new(RichText::new(&r.name).color(t.text)).truncate());
            ui.add_sized(egui::vec2(64.0, 20.0), egui::Label::new(RichText::new(&r.size).color(t.text_dim)));
            let state = if r.installed { tl!("Downloaded") } else { tl!("Not downloaded") };
            ui.add_sized(egui::vec2(110.0, 20.0), egui::Label::new(RichText::new(state).color(if r.installed { t.text } else { t.text_faint })));
            let base = format!("settings.aiModels.{}.{}", r.kind, r.id);
            if r.installed {
                let b = ui.button(tl!("Delete"));
                app.auto.add_response(&format!("{base}.delete"), &b, "Delete");
                if b.clicked() {
                    app.ui.status = match app.session.execute(r.delete, json!({"model": r.id})) {
                        Ok(_) => tlf!("Deleted {name}", name = r.name),
                        Err(e) => e.to_string(),
                    };
                }
            } else {
                let b = ui.button(tl!("Download"));
                app.auto.add_response(&format!("{base}.download"), &b, "Download");
                if b.clicked() {
                    app.ui.status = match app.session.execute(r.download.0, r.download.1.clone()) {
                        Ok(_) => tl!("Downloading the model; it's ready when the job finishes (Window ▸ Jobs)").into(),
                        Err(e) => e.to_string(),
                    };
                }
            }
        });
        ui.label(RichText::new(&r.detail).size(11.0).color(t.text_faint));
    }
    if let Some(d) = dir {
        ui.add_space(8.0);
        ui.label(RichText::new(tlf!("Kept in {dir}", dir = d)).size(11.5).color(t.text_dim));
    }
}
