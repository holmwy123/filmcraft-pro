//! Watch folders (FilmCraft Pro): new video and sound files in a project's watched folders come
//! into the project as they appear, once each.
//!
//! `file.addWatchFolder` watches a folder (`seen` lists files already brought in);
//! `file.syncWatchFolders` imports the files that are new and not written to in the last
//! [`SETTLE_SECS`] (a file still copying from a card waits for a later look). Pictures are never
//! brought in. The desktop app looks once each time a project is opened.

use std::path::Path;
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, str_p};
use crate::{Result, Session};

/// Video and sound files a watched folder brings in.
pub const MEDIA_EXT: &[&str] = &["mp4", "mov", "m4v", "mxf", "mts", "m2ts", "avi", "mkv", "webm", "wav", "mp3", "m4a", "aac", "aif", "aiff", "flac", "ogg"];

/// A file written to more recently than this is taken to be still copying.
pub const SETTLE_SECS: u64 = 10;

/// Whether `file` has something in it and nothing has written to it for [`SETTLE_SECS`].
pub fn settled(file: &str, now: SystemTime) -> bool {
    std::fs::metadata(file)
        .ok()
        .filter(|m| m.len() > 0)
        .and_then(|m| m.modified().ok())
        .is_some_and(|t| now.duration_since(t).is_ok_and(|age| age >= Duration::from_secs(SETTLE_SECS)))
}

/// The folder's own video and sound files (not its subfolders), sorted.
pub fn media_files(folder: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| MEDIA_EXT.contains(&e.to_ascii_lowercase().as_str())))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

fn add(s: &mut Session, p: &Value) -> Result<Value> {
    let path = str_p(p, "path").ok_or_else(|| bad("file.addWatchFolder", "`path` is required"))?.to_string();
    if !Path::new(&path).is_dir() {
        return Err(bad("file.addWatchFolder", format!("{path} is not a folder")));
    }
    let seen: Vec<String> =
        p.get("seen").and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default();
    s.edit("Watch Folder", |pr, _| {
        match pr.watch_folders.iter_mut().find(|w| w.path == path) {
            Some(w) => w.seen.extend(seen),
            None => pr.watch_folders.push(filmcraft_project::WatchFolder { path: path.clone(), seen: seen.into_iter().collect() }),
        }
        Ok(())
    })?;
    Ok(json!({"path": path, "watching": s.project.watch_folders.len()}))
}

fn sync(s: &mut Session, _p: &Value) -> Result<Value> {
    let now = SystemTime::now();
    let new: Vec<(usize, String)> = s
        .project
        .watch_folders
        .iter()
        .enumerate()
        .flat_map(|(i, w)| media_files(Path::new(&w.path)).into_iter().filter(|f| !w.seen.contains(f)).map(move |f| (i, f)))
        .filter(|(_, f)| settled(f, now))
        .collect();
    if new.is_empty() {
        return Ok(json!({"imported": []}));
    }
    // `seen` is written past the undo history: undoing an import must not bring the file back in
    // on the next look. A file that fails to import is marked too, so it is not retried forever.
    let (mut imported, mut failed) = (Vec::new(), Vec::new());
    for (i, file) in new {
        match s.execute("file.import", json!({"paths": [file]})) {
            Ok(_) => imported.push(file.clone()),
            Err(e) => failed.push(json!({"path": file, "error": e.to_string()})),
        }
        if let Some(w) = std::sync::Arc::make_mut(&mut s.project).watch_folders.get_mut(i) {
            w.seen.insert(file);
        }
    }
    Ok(json!({"imported": imported, "failed": failed}))
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "file.addWatchFolder",
            label: "Watch Folder…",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str,"seen":[str]?}"#,
            enabled: |_| Ok(()),
            run: add,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "file.syncWatchFolders",
            label: "Import New Files from Watch Folders",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: |s| if s.project.watch_folders.is_empty() { Err("the project watches no folders".into()) } else { Ok(()) },
            run: sync,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_sound_comes_in_once_and_pictures_never() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Session::default();
        s.execute("file.newProject", json!({"name": "W"})).unwrap();
        s.execute("file.addWatchFolder", json!({"path": dir.path().to_string_lossy()})).unwrap();
        let wav = dir.path().join("vo.wav");
        std::fs::write(&wav, crate::voiceover::write_wav_f32(&vec![0.0; 4800], 48_000)).unwrap();
        std::fs::write(dir.path().join("thumb.png"), b"not imported").unwrap();
        let first = s.execute("file.syncWatchFolders", json!({})).unwrap();
        assert_eq!(first["imported"], json!([]), "a file written to just now may still be copying");
        let old = SystemTime::now() - Duration::from_secs(SETTLE_SECS * 6);
        for f in ["vo.wav", "thumb.png"] {
            std::fs::File::options().write(true).open(dir.path().join(f)).unwrap().set_modified(old).unwrap();
        }
        let second = s.execute("file.syncWatchFolders", json!({})).unwrap();
        assert_eq!(second["imported"].as_array().map(Vec::len), Some(1), "{second}");
        let third = s.execute("file.syncWatchFolders", json!({})).unwrap();
        assert_eq!(third["imported"], json!([]), "a file comes in once");
        s.execute("edit.undo", json!({})).unwrap();
        s.execute("file.syncWatchFolders", json!({})).unwrap();
        let after_undo = s.execute("file.syncWatchFolders", json!({})).unwrap();
        assert_eq!(after_undo["imported"], json!([]), "undoing the import doesn't bring the file back in");
    }
}
