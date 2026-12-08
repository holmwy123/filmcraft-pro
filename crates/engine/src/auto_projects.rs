//! Auto projects (FilmCraft Pro): each new video folder gets a FilmCraft project, made when
//! FilmCraft opens (nothing runs in the background). Off until a channel folder is set.
//!
//! Under `<channel folder>/<channel>/<clips folder>/` (the clips folder level is left out when its
//! name is empty), the section folders whose names contain one of the *section filters*
//! (comma-separated, any case; empty: every section) hold one folder per video. Inside a section,
//! folders whose names contain the *skip filter* are left alone (empty: none). Only video
//! folders that appear after the first run are set up: the first run notes the ones already
//! there and makes nothing.
//!
//! A new video folder gets `<project dir>/<name>.fcproj` (the video folder itself without a
//! project dir) once it holds a video that has finished copying: its video and sound files
//! imported (never pictures), a sequence named after the folder at the first video's frame size
//! and rate (vertical footage gets a vertical sequence), and the folder watched
//! ([`crate::watch_folders`]) so later footage comes in when the project is opened.
//!
//! What was made is recorded in `<channel folder>/.filmcraft-pro-autosetup.json`, so a project
//! you delete or rename is not made again. Nothing that already exists is overwritten.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::Session;
use serde_json::{Value, json};

const VIDEO_EXT: &[&str] = &["mp4", "mov", "m4v", "mxf", "mts", "m2ts", "avi", "mkv", "webm"];
const STATE_FILE: &str = ".filmcraft-pro-autosetup.json";

pub struct Options {
    pub root: PathBuf,
    pub clips_folder: String,
    /// Section name filters (lowercase); empty: every section.
    pub sections: Vec<String>,
    /// Video folders whose name contains this (lowercase) are skipped; empty: none.
    pub skip: String,
    /// Where FilmCraft projects go; `None`: in the video folder.
    pub project_dir: Option<PathBuf>,
}

/// Settings ▸ Auto Projects (FilmCraft Pro).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AutoProjectPrefs {
    pub enabled: bool,
    /// The folders that each hold one folder per channel.
    pub roots: Vec<String>,
    /// The folder inside a channel that holds the sections; empty: the channel itself.
    pub clips_folder: String,
    /// Comma-separated section name filters; empty: all sections.
    pub sections: String,
    /// Video folders whose name contains this are skipped; empty: none.
    pub skip: String,
    /// Where new projects go; empty: in the video folder.
    pub project_dir: String,
}

impl AutoProjectPrefs {
    /// One [`Options`] for each channel folder that is set.
    pub fn options(&self) -> Vec<Options> {
        if !self.enabled {
            return Vec::new();
        }
        let sections: Vec<String> = self.sections.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
        self.roots
            .iter()
            .map(|r| r.trim())
            .filter(|r| !r.is_empty())
            .map(|root| Options {
                root: root.into(),
                clips_folder: self.clips_folder.trim().to_string(),
                sections: sections.clone(),
                skip: self.skip.trim().to_lowercase(),
                project_dir: Some(self.project_dir.trim()).filter(|d| !d.is_empty()).map(PathBuf::from),
            })
            .collect()
    }
}

/// What has been made, by video folder.
#[derive(Default)]
struct State {
    project: BTreeSet<String>,
}

impl State {
    fn load(root: &Path) -> State {
        let Ok(text) = std::fs::read_to_string(root.join(STATE_FILE)) else { return State::default() };
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let set = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        State { project: set("project") }
    }
    /// Every video folder there now counts as done.
    fn baseline(&mut self, opts: &Options) {
        for folder in video_folders(opts) {
            self.project.insert(folder.to_string_lossy().into_owned());
        }
    }
    fn save(&self, root: &Path) -> std::io::Result<()> {
        let v = json!({"project": self.project});
        std::fs::write(root.join(STATE_FILE), serde_json::to_string_pretty(&v).unwrap_or_default())
    }
}

fn ext_of(p: &Path) -> String {
    p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

fn is_hidden(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_none_or(|n| n.starts_with('.'))
}

fn subfolders(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir() && !is_hidden(p)).collect();
    out.sort();
    out
}

fn name_has(p: &Path, needle: &str) -> bool {
    p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(needle))
}

/// Every video folder: `<root>/<channel>/<clips folder>/<section>/<video>` for the sections and
/// skip filter of `opts`.
fn video_folders(opts: &Options) -> Vec<PathBuf> {
    subfolders(&opts.root)
        .into_iter()
        .map(|channel| if opts.clips_folder.is_empty() { channel } else { channel.join(&opts.clips_folder) })
        .filter(|c| c.is_dir())
        .flat_map(|c| subfolders(&c))
        .filter(|section| opts.sections.is_empty() || opts.sections.iter().any(|s| name_has(section, s)))
        .flat_map(|section| subfolders(&section))
        .filter(|video| opts.skip.is_empty() || !name_has(video, &opts.skip))
        .collect()
}

/// The folder's own video and sound files (not its subfolders, never pictures), sorted by name.
fn media_files(folder: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && !is_hidden(p))
        .filter(|p| crate::watch_folders::MEDIA_EXT.contains(&ext_of(p).as_str()))
        .collect();
    out.sort();
    out
}

/// A FilmCraft project for the folder: its media imported, and a sequence named `name` set up
/// for the first video (frame size, frame rate, sample rate). The folder is watched, so files
/// that land in it later come into the project while it is open in FilmCraft.
fn write_project(path: &Path, name: &str, folder: &Path, media: &[PathBuf]) -> Result<Value, String> {
    let mut s = Session::default();
    let run = |s: &mut Session, id: &str, p: Value| s.execute(id, p).map_err(|e| format!("{id}: {e}"));
    run(&mut s, "file.newProject", json!({"name": name}))?;
    let paths: Vec<String> = media.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    run(&mut s, "file.import", json!({"paths": paths}))?;
    run(&mut s, "file.addWatchFolder", json!({"path": folder.to_string_lossy(), "seen": paths}))?;
    let first_video = media.iter().find(|p| VIDEO_EXT.contains(&ext_of(p).as_str())).and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
    let mut items: Vec<_> = s.project.items.values().filter_map(|i| i.as_media().map(|m| (i.name.clone(), m.clone()))).collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    let video = items
        .iter()
        .filter(|(_, m)| m.info.video.is_some())
        .find(|(n, _)| Some(n) == first_video.as_ref())
        .or_else(|| items.iter().find(|(_, m)| m.info.video.is_some()))
        .ok_or("none of the files could be read as video")?;
    let v = video.1.info.video.as_ref().ok_or("no video")?;
    let fps = v.frame_rate.num as f64 / v.frame_rate.den.max(1) as f64;
    let mut params = json!({"name": name, "width": v.width, "height": v.height, "fps": fps});
    if let Some(a) = video.1.info.audio() {
        params["sampleRate"] = json!(a.sample_rate.max(8000));
    }
    run(&mut s, "file.newSequence", params)?;
    run(&mut s, "file.saveAs", json!({"path": path.to_string_lossy()}))?;
    Ok(json!({"width": v.width, "height": v.height, "fps": fps, "media": media.len()}))
}

/// Where a new file for the video folder goes: `<dir>/<name>.<ext>` (the video folder itself
/// without a `dir`). A file already there is never replaced.
fn destination(dir: Option<&Path>, folder: &Path, name: &str, ext: &str) -> PathBuf {
    dir.unwrap_or(folder).join(format!("{name}.{ext}"))
}

/// One pass over the folders: a project for each new folder whose footage has finished copying.
fn scan(opts: &Options, state: &mut State) -> Vec<Value> {
    let mut log = Vec::new();
    let now = std::time::SystemTime::now();
    for folder in video_folders(opts) {
        let key = folder.to_string_lossy().into_owned();
        let Some(name) = folder.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        if state.project.contains(&key) {
            continue;
        }
        let project = destination(opts.project_dir.as_deref(), &folder, &name, "fcproj");
        if project.exists() {
            state.project.insert(key);
            continue;
        }
        let media: Vec<PathBuf> = media_files(&folder).into_iter().filter(|p| crate::watch_folders::settled(&p.to_string_lossy(), now)).collect();
        if !media.iter().any(|p| VIDEO_EXT.contains(&ext_of(p).as_str())) {
            continue;
        }
        match write_project(&project, &name, &folder, &media) {
            Ok(info) => {
                log.push(json!({"made": project.to_string_lossy(), "sequence": info}));
                state.project.insert(key);
            }
            Err(e) => log.push(json!({"failed": project.to_string_lossy(), "error": e})),
        }
    }
    log
}

/// Set up the new video folders under `opts.root`; returns one line per project made or failed.
pub fn run(opts: &Options) -> Result<Vec<Value>, String> {
    if !opts.root.is_dir() {
        return Err(format!("{} is not a folder", opts.root.display()));
    }
    if let Some(dir) = &opts.project_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut state = State::load(&opts.root);
    if !opts.root.join(STATE_FILE).exists() {
        // The videos already there are yours: note them, make nothing for them.
        state.baseline(opts);
        state.save(&opts.root).map_err(|e| format!("{STATE_FILE}: {e}"))?;
        return Ok(Vec::new());
    }
    let log = scan(opts, &mut state);
    if !log.is_empty() {
        state.save(&opts.root).map_err(|e| format!("{STATE_FILE}: {e}"))?;
    }
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(root: &Path) -> Options {
        Options {
            root: root.into(),
            clips_folder: "Video Clips".into(),
            sections: vec!["long form".into(), "shorts".into()],
            skip: "finished".into(),
            project_dir: None,
        }
    }

    /// A file that looks long finished copying.
    fn old_file(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"not really a video").unwrap();
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(600);
        std::fs::File::options().write(true).open(path).unwrap().set_modified(old).unwrap();
    }

    #[test]
    fn only_new_video_folders_are_set_up_never_finished_or_frames() {
        let dir = tempfile::tempdir().unwrap();
        let clips = dir.path().join("brickstudios").join("Video Clips");
        let old = clips.join("1) Long Form").join("Pinball Machine 3.0");
        std::fs::create_dir_all(&old).unwrap();
        let o = opts(dir.path());
        assert!(run(&o).unwrap().is_empty(), "the first run only notes what is there");
        old_file(&old.join("a.mp4"));
        old_file(&clips.join("1) Long Form").join("1) Finished Long Form").join("Done").join("a.mp4"));
        old_file(&clips.join("3) Video Frames").join("Frame").join("a.mp4"));
        let new = clips.join("2) Shorts").join("New Short");
        old_file(&new.join("a.mp4"));
        let log = run(&o).unwrap();
        assert_eq!(log.len(), 1, "{log:?}");
        assert!(log[0]["failed"].as_str().is_some_and(|p| p.contains("New Short")), "only the new folder is tried: {log:?}");
    }

    #[test]
    fn footage_still_copying_waits_for_the_next_open() {
        let dir = tempfile::tempdir().unwrap();
        let o = opts(dir.path());
        run(&o).unwrap();
        let video = dir.path().join("ch").join("Video Clips").join("2) Shorts").join("v");
        std::fs::create_dir_all(&video).unwrap();
        std::fs::write(video.join("a.mp4"), b"just written").unwrap();
        assert!(run(&o).unwrap().is_empty(), "a file written to just now may still be copying");
    }

    #[test]
    fn pictures_in_the_video_folder_are_not_imported() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["a.mp4", "voice.wav", "thumb.png", "Thumb Photo.JPG"] {
            std::fs::write(dir.path().join(f), b"x").unwrap();
        }
        let names: Vec<_> = media_files(dir.path()).iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).collect();
        assert_eq!(names, ["a.mp4", "voice.wav"]);
    }
}
