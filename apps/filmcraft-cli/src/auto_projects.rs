//! `filmcraft-cli auto-projects` (FilmCraft Pro): set up every new video folder by itself.
//!
//! Under `<root>/<channel>/<clips folder>/` (by default `Video Clips`), the section folders whose
//! names contain "Long Form" or "Shorts" (`1) Long Form`, `2) Shorts`) hold one folder per video.
//! Other sections (`3) Video Frames`) and, inside a section, folders whose names contain
//! "Finished" (`1) Finished Long Form`: done videos, filed by hand) are left alone. Only video
//! folders that appear after the first run are set up: the first run notes the ones already
//! there and makes nothing. For each new video folder it makes, named after the folder, in
//! `--psd-dir` and `--project-dir` (both default to the video folder itself):
//!
//! - a thumbnail canvas `<name>.psd` (1920×1080 at 300 ppi, a white Background layer), at once;
//! - a FilmCraft project `<name>.fcproj` once the folder holds video and the files have stopped
//!   growing (still copying from a card): the folder's media imported, and a sequence named after
//!   the folder at the first video's frame size and rate, so vertical footage gets a vertical
//!   sequence.
//!
//! What was made is recorded in `<root>/.filmcraft-pro-autosetup.json`, so a file you delete or
//! rename is not made again. Nothing that already exists is overwritten.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use craft_psd::builder::{LayerSpec, PixelData, PsdBuilder};
use filmcraft_engine::Session;
use serde_json::{Value, json};

const VIDEO_EXT: &[&str] = &["mp4", "mov", "m4v", "mxf", "mts", "m2ts", "avi", "mkv", "webm"];
const OTHER_MEDIA_EXT: &[&str] = &["wav", "mp3", "m4a", "aac", "aif", "aiff", "flac", "ogg", "png", "jpg", "jpeg", "tif", "tiff", "gif"];
const STATE_FILE: &str = ".filmcraft-pro-autosetup.json";

pub(crate) struct Options {
    pub root: PathBuf,
    pub clips_folder: String,
    pub thumbnail: (u32, u32, f64),
    /// Where thumbnails go; `None`: in the video folder.
    pub psd_dir: Option<PathBuf>,
    /// Where FilmCraft projects go; `None`: in the video folder.
    pub project_dir: Option<PathBuf>,
    pub watch: bool,
    pub interval: std::time::Duration,
}

/// What has been made, by video folder.
#[derive(Default)]
struct State {
    psd: BTreeSet<String>,
    project: BTreeSet<String>,
}

impl State {
    fn load(root: &Path) -> State {
        let Ok(text) = std::fs::read_to_string(root.join(STATE_FILE)) else { return State::default() };
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let set = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        State { psd: set("psd"), project: set("project") }
    }
    /// Every video folder there now counts as done.
    fn baseline(&mut self, opts: &Options) {
        for folder in video_folders(opts) {
            let key = folder.to_string_lossy().into_owned();
            self.psd.insert(key.clone());
            self.project.insert(key);
        }
    }
    fn save(&self, root: &Path) -> std::io::Result<()> {
        let v = json!({"psd": self.psd, "project": self.project});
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

/// Section folders whose videos are set up (matched case-insensitively within the name).
const SECTIONS: &[&str] = &["long form", "shorts"];
/// Folders inside a section that are never set up: the finished videos.
const SKIPPED: &str = "finished";

fn name_has(p: &Path, needle: &str) -> bool {
    p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(needle))
}

/// Every video folder: `<root>/<channel>/<clips folder>/<Long Form or Shorts section>/<video>`,
/// leaving out the Finished folders.
fn video_folders(opts: &Options) -> Vec<PathBuf> {
    subfolders(&opts.root)
        .into_iter()
        .map(|channel| channel.join(&opts.clips_folder))
        .filter(|c| c.is_dir())
        .flat_map(|c| subfolders(&c))
        .filter(|section| SECTIONS.iter().any(|s| name_has(section, s)))
        .flat_map(|section| subfolders(&section))
        .filter(|video| !name_has(video, SKIPPED))
        .collect()
}

/// The folder's own media files (not its subfolders), sorted by name.
fn media_files(folder: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && !is_hidden(p))
        .filter(|p| {
            let e = ext_of(p);
            VIDEO_EXT.contains(&e.as_str()) || OTHER_MEDIA_EXT.contains(&e.as_str())
        })
        .collect();
    out.sort();
    out
}

/// A blank thumbnail canvas: one white layer named Background, at `dpi`.
fn write_thumbnail(path: &Path, (w, h, dpi): (u32, u32, f64)) -> Result<(), String> {
    let white = vec![255u8; w as usize * h as usize * 4];
    let mut b = PsdBuilder::new(w, h).resolution(dpi);
    b.push_layer(LayerSpec::new("Background", 0, 0, w, h, PixelData::Rgba8(white.clone())));
    b.composite(PixelData::Rgba8(white));
    let bytes = b.to_bytes().map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

/// A FilmCraft project for the folder: its media imported, and a sequence named `name` set up
/// for the first video (frame size, frame rate, sample rate).
fn write_project(path: &Path, name: &str, media: &[PathBuf]) -> Result<Value, String> {
    let mut s = Session::default();
    let run = |s: &mut Session, id: &str, p: Value| s.execute(id, p).map_err(|e| format!("{id}: {e}"));
    run(&mut s, "file.newProject", json!({"name": name}))?;
    let paths: Vec<String> = media.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    run(&mut s, "file.import", json!({"paths": paths}))?;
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

/// Where a new file for the video folder goes: `<dir>/<name>.<ext>`, or `<name> (<channel>).<ext>`
/// when another channel's video of the same name already has that file.
fn destination(dir: Option<&Path>, folder: &Path, name: &str, ext: &str) -> PathBuf {
    let Some(dir) = dir else { return folder.join(format!("{name}.{ext}")) };
    let plain = dir.join(format!("{name}.{ext}"));
    if !plain.exists() {
        return plain;
    }
    // <channel>/<clips folder>/<section>/<video>
    let channel = folder.ancestors().nth(3).and_then(|c| c.file_name()).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    dir.join(format!("{name} ({channel}).{ext}"))
}

/// One pass over the folders. `sizes` carries each folder's media size from the last pass: a
/// project waits until it is unchanged (the footage has finished copying), unless `settled`.
fn scan(opts: &Options, state: &mut State, sizes: &mut BTreeMap<String, u64>, settled: bool) -> Vec<Value> {
    let mut log = Vec::new();
    for folder in video_folders(opts) {
        let key = folder.to_string_lossy().into_owned();
        let Some(name) = folder.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        if !state.psd.contains(&key) {
            let psd = destination(opts.psd_dir.as_deref(), &folder, &name, "psd");
            if !psd.exists() {
                match write_thumbnail(&psd, opts.thumbnail) {
                    Ok(()) => log.push(json!({"made": psd.to_string_lossy()})),
                    Err(e) => {
                        log.push(json!({"failed": psd.to_string_lossy(), "error": e}));
                        continue;
                    }
                }
            }
            state.psd.insert(key.clone());
        }
        if state.project.contains(&key) {
            continue;
        }
        let project = destination(opts.project_dir.as_deref(), &folder, &name, "fcproj");
        if project.exists() {
            state.project.insert(key);
            continue;
        }
        let media = media_files(&folder);
        if !media.iter().any(|p| VIDEO_EXT.contains(&ext_of(p).as_str())) {
            continue;
        }
        let total: u64 = media.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
        let stable = settled || sizes.get(&key) == Some(&total);
        sizes.insert(key.clone(), total);
        if !stable {
            continue;
        }
        match write_project(&project, &name, &media) {
            Ok(info) => {
                log.push(json!({"made": project.to_string_lossy(), "sequence": info}));
                state.project.insert(key);
            }
            Err(e) => log.push(json!({"failed": project.to_string_lossy(), "error": e})),
        }
    }
    log
}

pub(crate) fn run(opts: &Options) -> Result<(), String> {
    if !opts.root.is_dir() {
        return Err(format!("{} is not a folder", opts.root.display()));
    }
    for dir in [&opts.psd_dir, &opts.project_dir].into_iter().flatten() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let first_run = !opts.root.join(STATE_FILE).exists();
    let mut state = State::load(&opts.root);
    if first_run {
        // The videos already there are yours: note them, make nothing for them.
        state.baseline(opts);
        state.save(&opts.root).map_err(|e| format!("{STATE_FILE}: {e}"))?;
        println!("{}", json!({"noted": state.project.len(), "note": "folders already there are left alone; new ones will be set up"}));
    }
    let mut sizes = BTreeMap::new();
    loop {
        let log = scan(opts, &mut state, &mut sizes, !opts.watch);
        for line in &log {
            println!("{line}");
        }
        if !log.is_empty() {
            state.save(&opts.root).map_err(|e| format!("{STATE_FILE}: {e}"))?;
        }
        if !opts.watch {
            return Ok(());
        }
        std::thread::sleep(opts.interval);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(root: &Path) -> Options {
        Options {
            root: root.into(),
            clips_folder: "Video Clips".into(),
            thumbnail: (64, 36, 300.0),
            psd_dir: None,
            project_dir: None,
            watch: false,
            interval: std::time::Duration::ZERO,
        }
    }

    #[test]
    fn a_new_video_folder_gets_a_thumbnail_and_only_once() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("brickstudios").join("Video Clips").join("1) Long Form").join("Lego Zoetrope");
        std::fs::create_dir_all(&video).unwrap();
        let o = opts(dir.path());
        let mut state = State::default();
        let log = scan(&o, &mut state, &mut BTreeMap::new(), true);
        let psd = video.join("Lego Zoetrope.psd");
        assert!(psd.exists(), "{log:?}");
        assert!(std::fs::read(&psd).unwrap().starts_with(b"8BPS"), "a Photoshop document");
        assert!(!video.join("Lego Zoetrope.fcproj").exists(), "no project before there is footage");
        std::fs::remove_file(&psd).unwrap();
        scan(&o, &mut state, &mut BTreeMap::new(), true);
        assert!(!psd.exists(), "a thumbnail the user deleted is not made again");
    }

    #[test]
    fn finished_videos_other_sections_and_old_folders_are_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let clips = dir.path().join("brickstudios").join("Video Clips");
        let old = clips.join("1) Long Form").join("Pinball Machine 3.0");
        let finished = clips.join("1) Long Form").join("1) Finished Long Form").join("Done");
        let frames = clips.join("3) Video Frames").join("Frame");
        for d in [&old, &finished, &frames] {
            std::fs::create_dir_all(d).unwrap();
        }
        let o = opts(dir.path());
        run(&o).unwrap();
        assert!(!old.join("Pinball Machine 3.0.psd").exists(), "a folder there before the first run is not touched");
        let new = clips.join("2) Shorts").join("New Short");
        std::fs::create_dir_all(&new).unwrap();
        run(&o).unwrap();
        assert!(new.join("New Short.psd").exists(), "a folder that appears later is set up");
        assert!(!clips.join("1) Long Form").join("1) Finished Long Form").join("1) Finished Long Form.psd").exists(), "Finished is not a video");
        assert!(std::fs::read_dir(&frames).unwrap().next().is_none(), "Video Frames is not looked at");
        assert!(std::fs::read_dir(&finished).unwrap().next().is_none(), "nothing inside Finished");
    }

    #[test]
    fn files_go_to_the_project_folders_and_same_names_stay_apart() {
        let dir = tempfile::tempdir().unwrap();
        let psds = dir.path().join("Project Folders").join("Photoshop");
        let mut o = opts(&dir.path().join("Channels"));
        o.psd_dir = Some(psds.clone());
        for channel in ["brickstudios", "Salience"] {
            std::fs::create_dir_all(dir.path().join("Channels").join(channel).join("Video Clips").join("2) Shorts")).unwrap();
        }
        run(&o).unwrap();
        for channel in ["brickstudios", "Salience"] {
            std::fs::create_dir_all(dir.path().join("Channels").join(channel).join("Video Clips").join("2) Shorts").join("Same Name")).unwrap();
        }
        run(&o).unwrap();
        let mut made: Vec<String> = std::fs::read_dir(&psds).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        made.sort();
        assert_eq!(made.len(), 2, "one thumbnail each, in the Photoshop folder: {made:?}");
        assert!(made.iter().any(|m| m == "Same Name.psd") && made.iter().any(|m| m.starts_with("Same Name (")), "{made:?}");
    }

    #[test]
    fn footage_still_growing_waits_for_the_next_pass() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("ch").join("Video Clips").join("2) Shorts").join("v");
        std::fs::create_dir_all(&video).unwrap();
        std::fs::write(video.join("a.mp4"), b"not really a video").unwrap();
        let o = opts(dir.path());
        let mut state = State::default();
        let mut sizes = BTreeMap::new();
        let first = scan(&o, &mut state, &mut sizes, false);
        assert!(first.iter().all(|l| !l["made"].as_str().is_some_and(|p| p.ends_with(".fcproj"))), "the first look only notes the size");
        assert!(sizes.values().next().is_some(), "the size is noted");
    }
}
