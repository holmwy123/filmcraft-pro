//! Library (FilmCraft Pro): clips saved once (an outro, bloopers: video, sound, effects,
//! transitions, as they sit on the timeline) and dropped into any project.
//!
//! `library.save` stores the selected clips, with the project items they use, as
//! `<library folder>/<name>.fclib`. `library.insert` puts an entry at the playhead like a paste
//! (overwrite, or insert with `insert`): media already in the project is reused by file path,
//! anything else is added to a "Library" bin. The folder is Settings `library.dir`, or `Library`
//! in the app's data folder.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use filmcraft_project::{ItemId, ItemKind, MediaRef, ProjectItem, TrackItem, TrackKind, Transition};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, bool_p, str_p};
use crate::{EngineError, Result, Session};

const FORMAT: &str = "filmcraft-pro.library-entry";
const EXT: &str = "fclib";

/// Settings ▸ Library.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LibraryPrefs {
    /// The library folder; empty: `Library` in the app's data folder.
    pub dir: String,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    format: String,
    version: u32,
    clips: Vec<(TrackKind, usize, TrackItem)>,
    #[serde(default)]
    transitions: Vec<(TrackKind, usize, Transition)>,
    items: BTreeMap<u64, ProjectItem>,
}

pub fn dir(s: &Session) -> Option<PathBuf> {
    let d = s.prefs.library.dir.trim();
    if !d.is_empty() {
        return Some(PathBuf::from(d));
    }
    crate::autosave::default_data_dir().map(|d| d.join("Library"))
}

fn entry_path(s: &Session, name: &str) -> Result<PathBuf> {
    let d = dir(s).ok_or_else(|| EngineError::Other("no library folder".into()))?;
    let safe = crate::export_tools::file_safe(name.trim());
    if safe.trim().is_empty() {
        return Err(bad("library", "the entry needs a name"));
    }
    Ok(d.join(format!("{safe}.{EXT}")))
}

/// The library's entries by name, sorted.
pub fn names(s: &Session) -> Vec<String> {
    let Some(d) = dir(s) else { return Vec::new() };
    let mut v: Vec<String> = std::fs::read_dir(d)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(EXT)))
        .filter_map(|p| p.file_stem().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    v.sort_by_key(|n| n.to_lowercase());
    v
}

/// An item a library entry can carry: one that doesn't point at other items.
fn standalone(k: &ItemKind) -> bool {
    !matches!(k, ItemKind::Sequence(_) | ItemKind::Subclip { .. } | ItemKind::Script(_)) && !format!("{k:?}").starts_with("Multicam")
}

fn save(s: &mut Session, p: &Value) -> Result<Value> {
    let saved_clip = std::mem::take(&mut s.state.clipboard);
    let saved_tr = std::mem::take(&mut s.state.clipboard_transitions);
    crate::commands::copy_selection(s);
    let clips = std::mem::replace(&mut s.state.clipboard, saved_clip);
    let transitions = std::mem::replace(&mut s.state.clipboard_transitions, saved_tr);
    if clips.is_empty() {
        return Err(bad("library.save", "select the clips to save first"));
    }
    let mut items = BTreeMap::new();
    for (_, _, c) in &clips {
        let it = s.project.items.get(&c.item).ok_or_else(|| bad("library.save", format!("clip `{}` has no project item", c.name)))?;
        if !standalone(&it.kind) {
            return Err(bad("library.save", format!("`{}` is a nested sequence, subclip or multicam; those can't go in the library yet", it.name)));
        }
        items.insert(c.item.0, it.clone());
    }
    let named = str_p(p, "name").map(str::to_owned);
    let mut name = named.clone().unwrap_or_else(|| clips[0].2.name.clone());
    let mut path = entry_path(s, &name)?;
    // from a menu (no name): the first clip's name, numbered when the library has it already
    let mut n = 2;
    while named.is_none() && path.exists() && n < 1000 {
        name = format!("{} {n}", clips[0].2.name);
        path = entry_path(s, &name)?;
        n += 1;
    }
    if path.exists() && !bool_p(p, "replace").unwrap_or(false) {
        return Err(bad("library.save", format!("the library already has `{name}` (pass replace to overwrite it)")));
    }
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| EngineError::Other(format!("{}: {e}", d.display())))?;
    }
    let entry = Entry { format: FORMAT.into(), version: 1, clips, transitions, items };
    let text = serde_json::to_string_pretty(&entry).map_err(|e| EngineError::Other(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| EngineError::Other(format!("{}: {e}", path.display())))?;
    Ok(json!({"name": name, "path": path.to_string_lossy(), "clips": entry.clips.len()}))
}

fn load(path: &Path) -> Result<Entry> {
    let text = std::fs::read_to_string(path).map_err(|e| EngineError::Other(format!("{}: {e}", path.display())))?;
    let e: Entry = serde_json::from_str(&text).map_err(|e| EngineError::Other(format!("{}: {e}", path.display())))?;
    if e.format != FORMAT {
        return Err(EngineError::Other(format!("{} is not a library entry", path.display())));
    }
    Ok(e)
}

fn file_of(k: &ItemKind) -> Option<&str> {
    match k {
        ItemKind::Media(m) => match &m.media {
            MediaRef::File { path } => Some(path),
            MediaRef::Generator(_) => None,
        },
        _ => None,
    }
}

fn insert(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").ok_or_else(|| bad("library.insert", "`name` is required"))?;
    let entry = load(&entry_path(s, name)?)?;
    if s.active_sequence().is_none() {
        return Err(EngineError::NoSequence);
    }
    let into_insert = bool_p(p, "insert").unwrap_or(false);
    s.edit_group("Insert from Library", |s| {
        // the project items: an item of the same file is reused, the rest added to a Library bin
        let mut map: HashMap<u64, ItemId> = HashMap::new();
        let mut added = 0;
        s.edit("Insert from Library", |pr, _| {
            for (old, it) in &entry.items {
                let same = file_of(&it.kind).and_then(|f| pr.items.values().find(|x| file_of(&x.kind) == Some(f)).map(|x| x.id));
                let id = match same {
                    Some(id) => id,
                    None => {
                        let bin = pr.root.children.iter().find_map(|b| match b {
                            filmcraft_project::BinEntry::Bin(b) if b.name == "Library" => Some(b.id),
                            _ => None,
                        });
                        let bin = bin.unwrap_or_else(|| pr.add_bin("Library", None));
                        let mut kind = it.kind.clone();
                        kind.reassign_ids(&mut || pr.alloc_id());
                        added += 1;
                        pr.add_item(&it.name, it.label, kind, Some(bin))
                    }
                };
                map.insert(*old, id);
            }
            Ok(())
        })?;
        let clips: Vec<_> = entry.clips.iter().filter_map(|(k, t, c)| map.get(&c.item.0).map(|id| (*k, *t, TrackItem { item: *id, ..c.clone() }))).collect();
        let saved = (std::mem::replace(&mut s.state.clipboard, clips), std::mem::replace(&mut s.state.clipboard_transitions, entry.transitions.clone()));
        let saved_markers = std::mem::take(&mut s.state.clipboard_markers);
        let saved_captions = std::mem::take(&mut s.state.caption_clipboard);
        let r = crate::commands::paste(s, into_insert);
        s.state.clipboard = saved.0;
        s.state.clipboard_transitions = saved.1;
        s.state.clipboard_markers = saved_markers;
        s.state.caption_clipboard = saved_captions;
        let r = r?;
        Ok(json!({"name": name, "clips": entry.clips.len(), "newItems": added, "paste": r}))
    })
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").ok_or_else(|| bad("library.delete", "`name` is required"))?;
    let path = entry_path(s, name)?;
    std::fs::remove_file(&path).map_err(|e| EngineError::Other(format!("{}: {e}", path.display())))?;
    Ok(json!({"deleted": name}))
}

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: false, named: crate::commands::NamedKeys::NONE }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "library.save",
            "Save to Library",
            &["Clip"],
            r#"{"name":str (default: the first clip's name)?,"replace":bool?}"#,
            |s| if s.state.selection.is_empty() { Err("select the clips to save".into()) } else { Ok(()) },
            save,
        ),
        spec(
            "library.list",
            "Library Entries",
            &[],
            "{}",
            |_| Ok(()),
            |s, _| Ok(json!({"dir": dir(s).map(|d| d.to_string_lossy().into_owned()), "entries": names(s)})),
        ),
        spec(
            "library.insert",
            "Insert from Library",
            &[],
            r#"{"name":str,"insert":bool (shift later clips instead of overwriting)?}"#,
            |s| if s.active_sequence().is_some() { Ok(()) } else { Err("no sequence".into()) },
            insert,
        ),
        spec("library.delete", "Delete Library Entry", &[], r#"{"name":str}"#, |_| Ok(()), delete),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_outro_saved_in_one_project_drops_into_another() {
        let lib = tempfile::tempdir().unwrap();
        let media = tempfile::tempdir().unwrap();
        let wav = media.path().join("outro music.wav");
        std::fs::write(&wav, crate::voiceover::write_wav_f32(&vec![0.0; 48_000], 48_000)).unwrap();

        let mut a = Session::default();
        a.prefs.library.dir = lib.path().to_string_lossy().into_owned();
        a.execute("file.newProject", json!({"name": "A"})).unwrap();
        a.execute("file.newSequence", json!({"name": "S"})).unwrap();
        a.execute("file.import", json!({"paths": [wav.to_string_lossy()]})).unwrap();
        let item = *a.project.items.keys().find(|k| a.project.items[k].as_media().is_some()).unwrap();
        a.execute("source.open", json!({"item": item.0})).unwrap();
        a.execute("playhead.set", json!({"frame": 0})).unwrap();
        a.execute("source.overwrite", json!({})).unwrap();
        a.execute("edit.selectAll", json!({})).unwrap();
        a.execute("library.save", json!({"name": "Outro"})).unwrap();
        assert!(a.execute("library.save", json!({"name": "Outro"})).is_err(), "an entry is not replaced by accident");
        assert_eq!(a.execute("library.list", json!({})).unwrap()["entries"], json!(["Outro"]));

        let mut b = Session::default();
        b.prefs.library.dir = a.prefs.library.dir.clone();
        b.execute("file.newProject", json!({"name": "B"})).unwrap();
        b.execute("file.newSequence", json!({"name": "S"})).unwrap();
        let r = b.execute("library.insert", json!({"name": "Outro"})).unwrap();
        assert_eq!(r["newItems"], 1, "{r}");
        let clips = |s: &Session| s.active_sequence().unwrap().audio_tracks.iter().map(|t| t.items.len()).sum::<usize>();
        assert!(clips(&b) > 0, "the clips land on the timeline");
        b.active_sequence().unwrap().check().unwrap();
        b.execute("playhead.end", json!({})).unwrap();
        let r = b.execute("library.insert", json!({"name": "Outro"})).unwrap();
        assert_eq!(r["newItems"], 0, "the second time the project's own item is reused");
    }
}
