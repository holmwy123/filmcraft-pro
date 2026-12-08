//! Updates from this fork's GitHub releases (`filmcraft-selfupdate`): the check at start, Help ▸
//! Check for Updates, and a window that offers the new build, downloads it and restarts into it.
//!
//! The check runs once per launch (no polling) on a worker thread, and only in a build the
//! workflow numbered (`FILMCRAFT_BUILD_NUMBER`). Such a build never asks the upstream project's
//! updater, so an upstream release can't replace it.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};

use filmcraft_selfupdate::{Config, Release};

use crate::FilmcraftApp;

/// This fork's repository and the running build's number.
pub(crate) fn config() -> Config {
    Config { repo: "holmwy123/filmcraft-pro", current_build: option_env!("FILMCRAFT_BUILD_NUMBER").and_then(|n| n.trim().parse().ok()) }
}

/// Whether this build updates itself from the fork's releases.
pub(crate) fn active() -> bool {
    config().current_build.is_some()
}

enum Phase {
    Idle,
    Checking(Receiver<Result<Option<Release>, String>>),
    UpToDate,
    Available(Release),
    Downloading { rel: Release, done: Arc<AtomicU64>, rx: Receiver<Result<PathBuf, String>> },
    Ready { rel: Release, zip: PathBuf },
    Failed(String),
}

/// The update state kept with the app.
pub(crate) struct ForkUpdate {
    phase: Phase,
    started: bool,
    open: bool,
    /// Whether the check that is running (or ran) was asked for, so "up to date" is worth saying.
    manual: bool,
}

impl Default for ForkUpdate {
    fn default() -> Self {
        Self { phase: Phase::Idle, started: false, open: false, manual: false }
    }
}

fn start_check(st: &mut ForkUpdate, manual: bool) {
    st.manual = manual;
    let (tx, rx) = channel();
    st.phase = Phase::Checking(rx);
    let _ = std::thread::Builder::new().name("filmcraft-update-check".into()).spawn(move || {
        let token = filmcraft_selfupdate::token();
        let _ = tx.send(filmcraft_selfupdate::latest(&config(), token.as_deref()));
    });
}

/// Help ▸ Check for Updates.
pub(crate) fn check(app: &mut FilmcraftApp) -> serde_json::Value {
    let st = &mut app.updates_rt.fork;
    st.open = true;
    if matches!(st.phase, Phase::Idle | Phase::UpToDate | Phase::Failed(_)) {
        start_check(st, true);
    }
    serde_json::json!({"status": "checking"})
}

/// Once per pass: the check at start (when the preference is on), and the progress of a running one.
pub(crate) fn tick(app: &mut FilmcraftApp) {
    let auto = app.updates_rt.startup_check;
    let st = &mut app.updates_rt.fork;
    if !st.started {
        st.started = true;
        if auto {
            start_check(st, false);
        }
    }
    let next = match &st.phase {
        Phase::Checking(rx) => rx.try_recv().ok().map(|r| match r {
            Ok(Some(rel)) => {
                st.open = true;
                Phase::Available(rel)
            }
            Ok(None) => Phase::UpToDate,
            Err(e) => {
                // A failed check at start stays quiet: no network or no sign-in is not news.
                st.open |= st.manual;
                Phase::Failed(e)
            }
        }),
        Phase::Downloading { rel, rx, .. } => rx.try_recv().ok().map(|r| match r {
            Ok(zip) => Phase::Ready { rel: rel.clone(), zip },
            Err(e) => {
                st.open = true;
                Phase::Failed(e)
            }
        }),
        _ => None,
    };
    if let Some(p) = next {
        st.phase = p;
    }
}

fn updates_dir() -> PathBuf {
    std::env::temp_dir().join("filmcraft-updates")
}

fn start_download(st: &mut ForkUpdate, rel: Release) {
    let done = Arc::new(AtomicU64::new(0));
    let (tx, rx) = channel();
    let (rel2, done2) = (rel.clone(), done.clone());
    let _ = std::thread::Builder::new().name("filmcraft-update-download".into()).spawn(move || {
        let token = filmcraft_selfupdate::token();
        let result = filmcraft_selfupdate::download(&config(), token.as_deref(), &rel2, &updates_dir(), &mut |d, _| {
            done2.store(d, Ordering::Relaxed);
            true
        });
        let _ = tx.send(result);
    });
    st.phase = Phase::Downloading { rel, done, rx };
}

/// The window, while it is open.
pub(crate) fn show(app: &mut FilmcraftApp, ctx: &egui::Context) {
    let clean = !app.session.is_dirty();
    let mut close_app = false;
    let st = &mut app.updates_rt.fork;
    if !st.open {
        return;
    }
    if matches!(st.phase, Phase::Checking(_) | Phase::Downloading { .. }) {
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }
    let mut open = true;
    let mut next: Option<Phase> = None;
    egui::Window::new(tl!("Updates")).open(&mut open).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
        ui.set_min_width(340.0);
        match &st.phase {
            Phase::Idle | Phase::Checking(_) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tl!("Checking for a newer build…"));
                });
            }
            Phase::UpToDate => {
                ui.label(tl!("FilmCraft is up to date."));
            }
            Phase::Available(rel) => {
                ui.strong(format!("{} {}", tl!("A newer build is available:"), rel.build));
                if !rel.notes.trim().is_empty() {
                    egui::ScrollArea::vertical().max_height(160.0).show(ui, |ui| {
                        ui.label(rel.notes.trim());
                    });
                }
                if ui.button(tl!("Download update")).clicked() {
                    next = Some(Phase::Idle);
                    start_download(st, rel.clone());
                }
            }
            Phase::Downloading { rel, done, .. } => {
                let got = done.load(Ordering::Relaxed);
                let frac = if rel.size > 0 { (got as f32 / rel.size as f32).clamp(0.0, 1.0) } else { 0.0 };
                ui.label(tl!("Downloading the update…"));
                ui.add(egui::ProgressBar::new(frac).text(format!("{} / {} MB", got / 1_000_000, rel.size / 1_000_000)));
            }
            Phase::Ready { rel, zip } => {
                ui.label(format!("{} {}", tl!("Build"), rel.build) + " " + &tl!("is downloaded and checked."));
                if !clean {
                    ui.label(tl!("Save your open documents, then restart to finish."));
                }
                if ui.add_enabled(clean, egui::Button::new(tl!("Restart to update"))).clicked() {
                    match std::env::current_exe()
                        .map_err(|e| e.to_string())
                        .and_then(|exe| filmcraft_selfupdate::install_and_restart(zip, rel.sha256.as_deref(), &exe))
                    {
                        Ok(()) => close_app = true,
                        Err(e) => next = Some(Phase::Failed(e)),
                    }
                }
            }
            Phase::Failed(e) => {
                ui.colored_label(ui.visuals().error_fg_color, format!("{} {e}", tl!("The update didn't work:")));
                if ui.button(tl!("Try again")).clicked() {
                    next = Some(Phase::Idle);
                    start_check(st, true);
                }
            }
        }
    });
    if let Some(p) = next {
        if !matches!(p, Phase::Idle) {
            st.phase = p;
        }
    }
    if !open {
        st.open = false;
    }
    if close_app {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

/// The state in words, for `ui.inspect`.
pub(crate) fn status_message(app: &FilmcraftApp) -> Option<String> {
    match &app.updates_rt.fork.phase {
        Phase::Idle | Phase::UpToDate => None,
        Phase::Checking(_) => Some("Checking for a newer build".into()),
        Phase::Available(r) => Some(format!("Build {} is available", r.build)),
        Phase::Downloading { .. } => Some("Downloading the update".into()),
        Phase::Ready { rel, .. } => Some(format!("Build {} is ready to install", rel.build)),
        Phase::Failed(e) => Some(format!("Update failed: {e}")),
    }
}
