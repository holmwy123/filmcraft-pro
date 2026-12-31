//! FilmCraft Pro: the Assistant panel. A chat with an AI model that operates FilmCraft through the
//! same tools outside agents use ([`crate::assistant`]). The model runs on this computer (Ollama,
//! LM Studio, llama.cpp or another OpenAI-style server) or in the cloud (Anthropic, OpenAI or
//! another OpenAI-style service, with the person's own key); the panel says which, and so whether
//! the project and screenshots leave the computer.
//!
//! Automation ids: `assistant.provider`, `assistant.model`, `assistant.settings`, `assistant.url`,
//! `assistant.key`, `assistant.saveKey`, `assistant.vision`, `assistant.confirmAll`,
//! `assistant.input`, `assistant.send`, `assistant.stop`, `assistant.newChat`, `assistant.allow`,
//! `assistant.deny`, `assistant.line.<n>`.

use egui::{Rect, RichText, vec2};

use crate::FilmcraftApp;

#[cfg(target_arch = "wasm32")]
pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    crate::dock::placeholder(ui, rect, &app.tokens, tl!("The assistant runs in the desktop app."));
}

/// The providers offered, as (prefs value, shown name).
const PROVIDERS: [(&str, &str); 6] = [
    ("ollama", "On this computer: Ollama"),
    ("lmStudio", "On this computer: LM Studio"),
    ("local", "On this computer: other server"),
    ("anthropic", "Cloud: Claude (Anthropic)"),
    ("openai", "Cloud: OpenAI"),
    ("cloud", "Cloud: other service"),
];

#[cfg(not(target_arch = "wasm32"))]
pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink2(vec2(8.0, 6.0))));
    let ui = &mut child;
    settings_bar(app, ui);
    if app.assistant.settings_open {
        settings(app, ui);
    }
    let local = crate::assistant::is_local(&app.session.prefs.assistant);
    let where_text = if local {
        tl!("Runs on this computer: your project and screenshots stay here.")
    } else {
        tl!("Runs in the cloud: your messages, project details and screenshots are sent to the provider.")
    };
    ui.label(RichText::new(where_text).small().color(t.text_dim));
    ui.separator();

    let input_h = 64.0;
    let approval_h = if app.assistant.approval.is_some() { 64.0 } else { 0.0 };
    let list_h = (ui.available_height() - input_h - approval_h - 12.0).max(40.0);
    transcript(app, ui, list_h);
    approval(app, ui);
    input(app, ui);
}

#[cfg(not(target_arch = "wasm32"))]
fn settings_bar(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let mut prefs = app.session.prefs.assistant.clone();
    ui.horizontal(|ui| {
        let shown = PROVIDERS.iter().find(|(k, _)| *k == prefs.provider).map_or(PROVIDERS[0].1, |(_, v)| *v);
        let r = crate::legacy_dropdown::Dropdown::from_id_salt("assistant-provider").width(210.0).selected_text(crate::i18n::t(shown)).show_ui(ui, |ui| {
            for (k, v) in PROVIDERS {
                ui.selectable_value(&mut prefs.provider, k.to_string(), crate::i18n::t(v));
            }
        });
        app.auto.add_response("assistant.provider", &r.response, &format!("{} {}", tl!("Model runs"), crate::i18n::t(shown)));
        let hint = crate::assistant::provider(&prefs).model;
        let mut model = prefs.model.clone();
        let r =
            ui.add(egui::TextEdit::singleline(&mut model).hint_text(if hint.is_empty() { tl!("model name").to_string() } else { hint }).desired_width(140.0));
        app.auto.add_response("assistant.model", &r, &format!("{} {}", tl!("Model"), model));
        if r.changed() {
            prefs.model = model;
        }
        let r = ui.selectable_label(app.assistant.settings_open, "⚙").on_hover_text(tl!("Assistant settings"));
        app.auto.add_response("assistant.settings", &r, tl!("Assistant settings"));
        if r.clicked() {
            app.assistant.settings_open = !app.assistant.settings_open;
        }
        let r = ui.button(tl!("New chat"));
        app.auto.add_response("assistant.newChat", &r, tl!("New chat"));
        if r.clicked() {
            app.assistant.new_chat();
        }
    });
    save(app, prefs);
}

#[cfg(not(target_arch = "wasm32"))]
fn save(app: &mut FilmcraftApp, prefs: filmcraft_engine::assistant_prefs::AssistantPrefs) {
    if prefs != app.session.prefs.assistant
        && let Err(e) = app.session.set_assistant_prefs(prefs)
    {
        app.ui.status = format!("{}: {e}", tl!("Could not save the assistant settings"));
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn settings(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let mut prefs = app.session.prefs.assistant.clone();
    let default_url = crate::assistant::provider(&filmcraft_engine::assistant_prefs::AssistantPrefs { base_url: String::new(), ..prefs.clone() }).base_url;
    egui::Grid::new("assistant-settings").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
        ui.label(tl!("Address"));
        let mut url = prefs.base_url.clone();
        let r = ui.add(egui::TextEdit::singleline(&mut url).hint_text(default_url).desired_width(240.0));
        app.auto.add_response("assistant.url", &r, &format!("{} {}", tl!("Address"), url));
        if r.changed() {
            prefs.base_url = url;
        }
        ui.end_row();
        if crate::assistant::needs_key(&prefs) {
            ui.label(tl!("API key"));
            ui.horizontal(|ui| {
                let source = crate::assistant::key_source(&prefs.provider);
                let hint = match source {
                    Some("environment") => tl!("set in the environment"),
                    Some(_) => tl!("saved in the system's credential store"),
                    None => tl!("paste your key"),
                };
                let r = ui.add(egui::TextEdit::singleline(&mut app.assistant.key_draft).password(true).hint_text(hint).desired_width(180.0));
                app.auto.add_response("assistant.key", &r, tl!("API key"));
                let r = ui.button(if app.assistant.key_draft.is_empty() && source == Some("store") { tl!("Forget") } else { tl!("Save key") });
                app.auto.add_response("assistant.saveKey", &r, tl!("Save key"));
                if r.clicked() {
                    let key = std::mem::take(&mut app.assistant.key_draft);
                    app.ui.status = match crate::assistant::save_key(&prefs.provider, &key) {
                        Ok(()) if key.trim().is_empty() => tl!("The API key was removed.").to_string(),
                        Ok(()) => tl!("The API key is saved in the system's credential store.").to_string(),
                        Err(e) => format!("{}: {e}", tl!("Could not save the API key")),
                    };
                }
            });
            ui.end_row();
        }
        ui.label("");
        let r = ui.checkbox(&mut prefs.vision, tl!("Send screenshots (the model reads images)"));
        app.auto.add_response("assistant.vision", &r, tl!("Send screenshots (the model reads images)"));
        ui.end_row();
        ui.label("");
        let r = ui.checkbox(&mut prefs.confirm_all, tl!("Ask before every change"));
        app.auto.add_response("assistant.confirmAll", &r, tl!("Ask before every change"));
        ui.end_row();
    });
    if matches!(prefs.provider.as_str(), "anthropic" | "openai") && !prefs.vision {
        // these cloud models all read images
        prefs.vision = true;
    }
    save(app, prefs);
}

#[cfg(not(target_arch = "wasm32"))]
fn transcript(app: &mut FilmcraftApp, ui: &mut egui::Ui, height: f32) {
    use crate::assistant::Line;
    let t = app.tokens;
    egui::ScrollArea::vertical().id_salt("assistant-transcript").max_height(height).min_scrolled_height(height).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
        if app.assistant.lines.is_empty() {
            ui.label(RichText::new(tl!("Ask the assistant to edit for you: \"cut the first clip at 3 seconds\", \"add a cross dissolve between every clip\", \"make the title bigger and centre it\".")).color(t.text_dim));
        }
        let lines = app.assistant.lines.clone();
        for (i, line) in lines.iter().enumerate() {
            let r = match line {
                Line::User(s) => ui.add(egui::Label::new(RichText::new(s).strong().color(t.text)).wrap()),
                Line::Reply(s) => ui.add(egui::Label::new(RichText::new(s).color(t.text)).wrap()),
                Line::Tool { detail, ok, summary, .. } => {
                    let mark = match ok {
                        None => "…",
                        Some(true) => "✓",
                        Some(false) => "✗",
                    };
                    let colour = if *ok == Some(false) { t.danger } else { t.text_dim };
                    ui.add(egui::Label::new(RichText::new(format!("{mark} {detail}")).small().monospace().color(colour)).wrap()).on_hover_text(summary.as_str())
                }
                Line::Error(s) => ui.add(egui::Label::new(RichText::new(format!("{}: {s}", tl!("Problem"))).color(t.danger)).wrap()),
            };
            let label = match line {
                Line::User(s) | Line::Reply(s) | Line::Error(s) => s.clone(),
                Line::Tool { detail, ok, .. } => format!("{} {detail}", if *ok == Some(false) { tl!("failed") } else { tl!("ran") }),
            };
            app.auto.add_response(&format!("assistant.line.{i}"), &r, &label.chars().take(200).collect::<String>());
            ui.add_space(4.0);
        }
        if app.assistant.busy() && app.assistant.approval.is_none() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(tl!("Working…")).color(t.text_dim));
            });
        }
    });
    // the newest reply, for screen readers: a polite live region away from the person's focus
    if let Some(text) = app.assistant.announce.take() {
        let id = egui::Id::unique("assistant-announce");
        ui.ctx().accesskit_node_builder(id, |node| {
            node.set_role(egui::accesskit::Role::Status);
            node.set_live(egui::accesskit::Live::Polite);
            node.set_label(text);
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn approval(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let Some(summary) = app.assistant.approval.as_ref().map(|a| a.summary.clone()) else { return };
    let t = app.tokens;
    egui::Frame::group(ui.style()).stroke(egui::Stroke::new(1.0, t.accent)).show(ui, |ui| {
        ui.label(RichText::new(tl!("The assistant wants to run:")).strong());
        ui.label(RichText::new(&summary).monospace().small());
        ui.horizontal(|ui| {
            let r = ui.button(tl!("Allow"));
            app.auto.add_response("assistant.allow", &r, tl!("Allow"));
            if r.clicked() {
                app.assistant.answer(true);
            }
            let r = ui.button(tl!("Don't allow"));
            app.auto.add_response("assistant.deny", &r, tl!("Don't allow"));
            if r.clicked() {
                app.assistant.answer(false);
            }
        });
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn input(app: &mut FilmcraftApp, ui: &mut egui::Ui) {
    let busy = app.assistant.busy();
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 70.0).max(80.0);
        let r = ui.add(
            egui::TextEdit::multiline(&mut app.assistant.input)
                .id_salt("assistant-input")
                .hint_text(tl!("Message the assistant (Enter sends, Shift+Enter for a new line)"))
                .desired_rows(2)
                .desired_width(w),
        );
        app.auto.add_response("assistant.input", &r, &format!("{} {}", tl!("Message the assistant"), app.assistant.input));
        let enter = r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
        if busy {
            let b = ui.button(tl!("Stop"));
            app.auto.add_response("assistant.stop", &b, tl!("Stop"));
            if b.clicked() {
                app.assistant.stop();
            }
        } else {
            let b = ui.button(tl!("Send"));
            app.auto.add_response("assistant.send", &b, tl!("Send"));
            if b.clicked() || enter {
                // Enter has already put a line break in the text
                let text = std::mem::take(&mut app.assistant.input);
                let prefs = app.session.prefs.assistant.clone();
                app.assistant.send(text, &prefs, ui.ctx());
                r.request_focus();
            }
        }
    });
}
