//! Essential Graphics ▸ Browse (Graphics Templates), the template properties in the Edit tab and
//! the Export As Motion Graphics Template / Replace Fonts dialogs, driven headless through the
//! control channel (like `graphics_ui.rs`). With `FILMCRAFT_UI_SHOTS=<dir>` it also renders the
//! UI with wgpu and writes PNGs there for review.

use crate::support::{Drive, builder, demo_session, driver, launch, reveal_in_panel, save_shot, start, with_shots};
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

driver!(Driver);

impl Driver {
    fn demo(data: &str) -> Self {
        let mut session = demo_session();
        let dir = std::env::temp_dir().join(format!("filmcraft-gfx-ui-{data}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        session.prefs_path = Some(dir.join("prefs.json"));
        let (harness, tx) = launch(session, with_shots(builder()));
        start(Driver { harness, tx })
    }
    fn shot(&mut self, name: &str) {
        save_shot(self, 8, &format!("{name}.png"));
    }
    /// Scrolls the panel that holds element `id` until the element sits in the panel's upper part.
    fn reveal(&mut self, id: &str) {
        reveal_in_panel(self, id);
    }
    fn clips_named(&mut self, name: &str) -> Vec<u64> {
        let q = self.exec("sequence.inspect", json!({}));
        let mut out = Vec::new();
        for t in q["video"].as_array().cloned().unwrap_or_default() {
            for c in t["items"].as_array().cloned().unwrap_or_default() {
                if c["name"] == name {
                    out.push(c["clip"].as_u64().unwrap());
                }
            }
        }
        out
    }
}

#[test]
fn browse_search_apply_and_edit_template_properties() {
    let mut d = Driver::demo("browse");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.frames(4);
    let items = d.ids("gfxTemplates.item.");
    assert!(items.len() >= 8, "built-in templates listed: {items:?}");
    assert!(items.contains(&"gfxTemplates.item.builtin:end-credits-roll".to_string()));
    d.shot("templates-browse");
    // search narrows the list
    d.ok("ui.click", json!({"id": "gfxTemplates.search"}));
    d.ok("ui.type", json!({"text": "credits"}));
    d.frames(3);
    assert_eq!(d.ids("gfxTemplates.item."), vec!["gfxTemplates.item.builtin:end-credits-roll"]);
    // select and apply
    d.exec("playhead.set", json!({"seconds": 300}));
    d.ok("ui.click", json!({"id": "gfxTemplates.item.builtin:end-credits-roll"}));
    d.ok("ui.click", json!({"id": "gfxTemplates.apply"}));
    d.frames(3);
    let clips = d.clips_named("End Credits – Roll");
    assert_eq!(clips.len(), 1, "applied once");
    // the Edit tab shows the template's properties; editing one runs graphics.template.set
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "edit", "query": ""}}));
    d.frames(3);
    let ctl = d.ids("gfxTemplates.control.");
    assert!(ctl.contains(&"gfxTemplates.control.heading".to_string()), "{ctl:?}");
    d.shot("templates-edit");
    d.ok("ui.click", json!({"id": "gfxTemplates.control.heading"}));
    d.ok("ui.key", json!({"key": "Cmd+A"}));
    d.ok("ui.type", json!({"text": "THANKS"}));
    d.frames(2);
    let c = d.exec("graphics.template.controls", json!({"clip": clips[0]}));
    assert_eq!(c["controls"][0]["value"], "THANKS", "{c}");
    // the roll options are in Responsive Design - Time (no layer selected)
    d.exec("graphics.selectLayer", json!({"clip": clips[0], "layers": []}));
    d.frames(3);
    assert!(d.ids("graphics.roll.").contains(&"graphics.roll.startOffScreen".to_string()));
    assert!(d.ids("graphics.time.").contains(&"graphics.time.intro".to_string()));
}

#[test]
fn basic_title_from_browse_creates_one_editable_text_layer() {
    let name = "Title – Basic";
    let mut d = Driver::demo("basic-title");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse", "category": "Titles", "query": "basic"}}));
    d.frames(4);
    assert_eq!(d.ids("gfxTemplates.item."), vec!["gfxTemplates.item.builtin:title-basic"]);
    d.exec("playhead.set", json!({"seconds": 300}));
    let card = d.harness.get_by_label(name);
    assert_eq!(card.accesskit_node().role(), egui::Role::Button);
    assert_eq!(card.accesskit_node().toggled(), Some(egui::accesskit::Toggled::False));
    card.focus();
    d.frames(2);
    assert!(d.harness.get_by_label(name).is_focused());
    d.ok("ui.key", json!({"key": "Space"}));
    d.frames(2);
    assert_eq!(d.harness.get_by_label(name).accesskit_node().toggled(), Some(egui::accesskit::Toggled::True));
    d.shot("basic-title-browse");
    d.harness.get_by_label("Apply").focus();
    d.frames(2);
    assert!(d.harness.get_by_label("Apply").is_focused());
    d.ok("ui.key", json!({"key": "Enter"}));
    d.frames(3);

    let clips = d.clips_named(name);
    assert_eq!(clips.len(), 1, "applied once");
    let clip = clips[0];
    let graphic = d.exec("graphics.list", json!({"clip": clip}));
    let layers = graphic["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 1, "{graphic}");
    assert_eq!(layers[0]["kind"], "text", "{graphic}");
    assert_eq!(layers[0]["text"], "Title", "{graphic}");

    d.ok("ui.click", json!({"id": "gfxTemplates.control.title"}));
    d.ok("ui.key", json!({"key": "Cmd+A"}));
    d.ok("ui.type", json!({"text": "Opening title"}));
    d.frames(2);
    let edited = d.exec("graphics.list", json!({"clip": clip}));
    assert_eq!(edited["layers"][0]["text"], "Opening title", "{edited}");
}

#[test]
fn drag_template_onto_the_timeline() {
    let mut d = Driver::demo("drag");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse", "query": "tag"}}));
    d.frames(4);
    let before = d.clips_named("Callout – Tag").len();
    d.ok("ui.drag", json!({"from": {"id": "gfxTemplates.item.builtin:callout-tag"}, "to": {"id": "timeline.tracks", "fx": 0.85, "fy": 0.08}, "steps": 16}));
    d.frames(4);
    assert_eq!(d.clips_named("Callout – Tag").len(), before + 1, "dropped on the timeline");
}

#[test]
fn export_dialog_and_install_round_trip() {
    let mut d = Driver::demo("export");
    d.exec("playhead.set", json!({"seconds": 300}));
    let r = d.exec("graphics.newText", json!({"text": "Exported Title"}));
    let clip = r["clip"].as_u64().unwrap();
    // the menu item opens the dialog
    let v = d.exec("graphics.template.export", json!({}));
    assert_eq!(v["dialog"], "exportTemplate");
    d.frames(3);
    assert!(d.ids("exportTemplate.").contains(&"exportTemplate.ok".to_string()));
    let st = d.ok("ui.inspect", json!({}));
    let draft = st["ui"]["gfx_templates"]["export"].clone();
    assert_eq!(draft["clip"], clip, "{draft}");
    d.ok("ui.click", json!({"id": "exportTemplate.name"}));
    d.ok("ui.key", json!({"key": "Cmd+A"}));
    d.ok("ui.type", json!({"text": "UI Title"}));
    d.ok("ui.click", json!({"id": "exportTemplate.ok"}));
    d.frames(3);
    let list = d.exec("graphics.template.list", json!({"source": "user"}));
    assert_eq!(list[0]["name"], "UI Title", "{list}");
    assert_eq!(list[0]["controls"][0]["kind"], "text");
    // the new template shows in Browse
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse", "query": ""}}));
    d.frames(130);
    assert!(d.ids("gfxTemplates.item.").contains(&"gfxTemplates.item.user:ui-title".to_string()));
    // Replace Fonts dialog
    let v = d.exec("file.replaceFonts", json!({}));
    assert_eq!(v["dialog"], "replaceFonts");
    d.frames(3);
    assert!(d.ids("replaceFonts.").contains(&"replaceFonts.ok".to_string()));
    d.ok("ui.set", json!({"gfxTemplates": {"replace": {"from": "Inter", "to": "Noto Serif"}}}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "replaceFonts.ok"}));
    d.frames(2);
    let used = d.exec("graphics.fonts.used", json!({}));
    assert!(used.as_array().unwrap().iter().any(|f| f["family"] == "Noto Serif"), "{used}");
}

#[test]
fn type_tool_selection_styles_characters() {
    let mut d = Driver::demo("chars");
    d.exec("playhead.set", json!({"seconds": 300}));
    let r = d.exec("graphics.newText", json!({"text": "Hello World"}));
    let clip = r["clip"].as_u64().unwrap();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.exec("graphics.selectLayer", json!({"clip": clip, "layers": [0]}));
    // a Type-tool selection of "World" (bytes 6..11)
    d.ok("ui.set", json!({"tool": "Type", "gfxEdit": {"clip": clip, "layer": 0, "caret": 11, "anchor": 6}}));
    d.frames(3);
    d.reveal("graphics.prop.faux_bold");
    d.ok("ui.click", json!({"id": "graphics.prop.faux_bold"}));
    d.frames(2);
    let l = d.exec("graphics.list", json!({"clip": clip}));
    assert_eq!(l["layers"][0]["styles"], json!([{"start": 6, "end": 11, "fauxBold": true}]), "{l}");
    let hist = d.exec("history.list", json!({}));
    assert_eq!(hist["undo"].as_array().unwrap().last().unwrap(), "Character Style");
}

/// #611: installing a file FilmCraft refuses (a ZIP — EffectCraft's template package renamed
/// to .fcgt) from the Browse panel must say why on the status bar, not do nothing.
#[test]
fn install_refused_shows_the_reason_on_the_status_bar() {
    let mut d = Driver::demo("install-refused");
    let file = std::env::temp_dir().join(format!("filmcraft-gfx-ui-zip-{}.fcgt", std::process::id()));
    std::fs::write(&file, [0x50u8, 0x4b, 0x03, 0x04]).unwrap();
    let picked = file.to_string_lossy().to_string();
    d.harness.state_mut().hooks.pick_open_file = Some(Box::new(move |_, _| Some(picked.clone())));
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.ok("ui.click", json!({"id": "gfxTemplates.install"}));
    let st = d.ok("ui.inspect", json!({}));
    let _ = std::fs::remove_file(&file);
    let msg = st["ui"]["status"].as_str().unwrap_or_default().to_lowercase();
    assert!(msg.contains("zip archive"), "the refused install left no visible reason: {:?}", st["ui"]["status"]);
}

/// The browse grid: the star marks a favourite and the star filter keeps only favourites, the
/// Built-in chip leaves out installed templates, and an applied template moves to the front.
#[test]
fn browse_favourites_chips_and_recently_used_first() {
    let mut d = Driver::demo("favs");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.frames(4);
    let items = d.ids("gfxTemplates.item.");
    let last = items.last().cloned().unwrap();
    let last_id = last.trim_start_matches("gfxTemplates.item.").to_string();
    assert_ne!(items[0], last, "several templates");
    // star the last one and filter to favourites
    d.reveal(&format!("gfxTemplates.star.{last_id}"));
    d.ok("ui.click", json!({"id": format!("gfxTemplates.star.{last_id}")}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "gfxTemplates.favoritesOnly"}));
    d.frames(2);
    assert_eq!(d.ids("gfxTemplates.item."), vec![last.clone()], "only the favourite");
    d.ok("ui.click", json!({"id": "gfxTemplates.favoritesOnly"}));
    d.frames(2);
    // every template shipped with the app is built in
    d.ok("ui.click", json!({"id": "gfxTemplates.chip.builtin"}));
    d.frames(2);
    assert_eq!(d.ids("gfxTemplates.item.").len(), items.len());
    d.ok("ui.click", json!({"id": "gfxTemplates.chip.mine"}));
    d.frames(2);
    assert!(d.ids("gfxTemplates.item.").is_empty(), "nothing installed yet");
    d.ok("ui.click", json!({"id": "gfxTemplates.chip.all"}));
    d.frames(2);
    // applying the last template moves it to the front
    d.reveal(&last);
    d.ok("ui.click", json!({"id": last}));
    d.ok("ui.click", json!({"id": "gfxTemplates.apply"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.frames(3);
    assert_eq!(d.ids("gfxTemplates.item.").first(), Some(&last), "recently used first");
}

/// The list view shows the same templates as rows: wider and shorter than the grid's cards.
#[test]
fn browse_list_view_shows_the_same_templates_as_rows() {
    let mut d = Driver::demo("list");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.frames(4);
    let grid = d.ids("gfxTemplates.item.");
    let card = d.expect_rect(&grid[0]);
    d.ok("ui.click", json!({"id": "gfxTemplates.view.list"}));
    d.frames(3);
    let rows = d.ids("gfxTemplates.item.");
    let mut a = grid.clone();
    let mut b = rows.clone();
    a.sort();
    b.sort();
    assert_eq!(a, b, "the same templates");
    let row = d.expect_rect(&rows[0]);
    assert!(row[3] < card[3] && row[2] > card[2], "rows are wider and shorter: {row:?} vs {card:?}");
    d.ok("ui.click", json!({"id": "gfxTemplates.view.grid"}));
    d.frames(2);
    let first = d.ids("gfxTemplates.item.")[0].clone();
    assert!(d.expect_rect(&first)[3] > row[3], "back to cards");
}

/// A new folder takes a typed name; a template moved into it leaves the top level and shows when
/// the folder is opened.
#[test]
fn browse_folders_hold_templates() {
    let mut d = Driver::demo("folders");
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.ok("ui.menu.invoke", json!({"id": "window.panel.EssentialGraphics"}));
    d.ok("ui.set", json!({"gfxTemplates": {"tab": "browse"}}));
    d.frames(4);
    let top = d.ids("gfxTemplates.item.");
    d.ok("ui.click", json!({"id": "gfxTemplates.newFolder"}));
    d.frames(2);
    assert!(d.has("gfxTemplates.folderName"), "the new folder's name is ready to type");
    d.ok("ui.key", json!({"key": "Enter"}));
    d.frames(2);
    assert!(d.has("gfxTemplates.folder.Folder 1"));
    let id = top[0].trim_start_matches("gfxTemplates.item.").to_string();
    d.harness.state_mut().ui.gfx_templates.file(&id, Some("Folder 1"));
    d.frames(2);
    assert_eq!(d.ids("gfxTemplates.item.").len(), top.len() - 1, "filed away");
    d.ok("ui.click", json!({"id": "gfxTemplates.folder.Folder 1"}));
    d.frames(2);
    assert_eq!(d.ids("gfxTemplates.item."), vec![top[0].clone()], "the folder shows it");
    d.ok("ui.click", json!({"id": "gfxTemplates.folderBack"}));
    d.frames(2);
    assert_eq!(d.ids("gfxTemplates.item.").len(), top.len() - 1);
}
