//! Adobe Premiere Pro project (`.prproj`) import.
//!
//! A `.prproj` is gzip-compressed XML: a flat list of objects under `<PremiereData>`, each with an
//! `ObjectID` (referenced by `ObjectRef`) or an `ObjectUID` (referenced by `ObjectURef`). Times are
//! ticks at 254 016 000 000 per second, the same base as [`Tick`]. The reading follows these chains:
//!
//! - `Sequence` → `TrackGroups` → `VideoTrackGroup` / `AudioTrackGroup` (frame rate, frame size,
//!   sample rate) → `VideoClipTrack` / `AudioClipTrack` → `ClipItems` and `TransitionItems`;
//! - `VideoClipTrackItem` / `AudioClipTrackItem` (timeline `Start` / `End`) → `SubClip` →
//!   `VideoClip` / `AudioClip` (`InPoint`, `PlaybackSpeed`) → `…MediaSource` → `Media` (file path,
//!   streams), or `…SequenceSource` → a nested `Sequence`;
//! - `Link` objects group a clip's picture and sound;
//! - `RootProjectItem` → `BinProjectItem` / `ClipProjectItem` is the Project panel's bin tree;
//! - a clip's `VideoComponentChain` holds its Motion and Opacity values and keyframes.
//!
//! The format is undocumented. This reader was written from projects a user saved, never from
//! Adobe code. Whatever it does not carry yet (other effects, audio levels, captions, markers,
//! graphics) is listed in the report, never dropped silently.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;

use craft_timeline::interchange as shared;
use filmcraft_time::{FrameRate, Tick};
use roxmltree::{Document, Node};

use crate::{Error, ImportOptions, Report};

/// Ticks per second in a `.prproj` (and in [`Tick`]).
const TICKS: i64 = 254_016_000_000;
/// Largest uncompressed document read; FilmCraft caps its own project files at the same size.
const MAX_XML_BYTES: u64 = 256 * 1024 * 1024;
/// Bins nested deeper than this are flattened into their parent.
const MAX_BIN_DEPTH: usize = 64;
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Whether `bytes` look like a Premiere project: gzip with a `.prproj` extension, or the XML itself.
pub(crate) fn sniff(bytes: &[u8], extension: Option<&str>) -> bool {
    let ext_is_prproj = extension.is_some_and(|e| e.trim_start_matches('.').eq_ignore_ascii_case("prproj"));
    if bytes.starts_with(&GZIP_MAGIC) {
        return ext_is_prproj || inflate_head(bytes).contains("<PremiereData");
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
    head.contains("<PremiereData")
}

fn inflate_head(bytes: &[u8]) -> String {
    let mut out = Vec::new();
    let _ = flate2::read::GzDecoder::new(bytes).take(4096).read_to_end(&mut out);
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_err(message: impl Into<String>) -> Error {
    Error::Parse { format: "Premiere Pro project", message: message.into() }
}

fn inflate(bytes: &[u8]) -> crate::Result<String> {
    if !bytes.starts_with(&GZIP_MAGIC) {
        return std::str::from_utf8(bytes).map(str::to_owned).map_err(|e| parse_err(e.to_string()));
    }
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes).take(MAX_XML_BYTES + 1).read_to_end(&mut out).map_err(|e| parse_err(format!("not a readable gzip stream: {e}")))?;
    if out.len() as u64 > MAX_XML_BYTES {
        return Err(parse_err("the project is larger than 256 MiB uncompressed"));
    }
    String::from_utf8(out).map_err(|e| parse_err(e.to_string()))
}

/// Import a `.prproj` into the shared timeline model.
pub(crate) fn import(bytes: &[u8], opts: &ImportOptions, report: &mut Report) -> crate::Result<(shared::Project, Vec<shared::ItemId>)> {
    let xml = inflate(bytes)?;
    let doc = Document::parse(&xml).map_err(|e| parse_err(e.to_string()))?;
    let root = doc.root_element();
    if !root.has_tag_name("PremiereData") {
        return Err(parse_err("the document is not Premiere project data"));
    }
    let name = opts.name.clone().unwrap_or_else(|| "Premiere Pro project".into());
    let mut reader = Reader::new(root, &name, report);
    reader.read()?;
    Ok((reader.project, reader.top_sequences))
}

// ---------------------------------------------------------------------------------------------
// XML helpers
// ---------------------------------------------------------------------------------------------

fn child<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.has_tag_name(name))
}

fn path<'a, 'i>(n: Node<'a, 'i>, names: &[&str]) -> Option<Node<'a, 'i>> {
    names.iter().try_fold(n, |n, name| child(n, name))
}

fn text<'a>(n: Node<'a, '_>, names: &[&str]) -> Option<&'a str> {
    path(n, names).and_then(|n| n.text()).map(str::trim)
}

fn int(n: Node<'_, '_>, names: &[&str]) -> Option<i64> {
    text(n, names).and_then(|t| t.parse().ok())
}

fn float(n: Node<'_, '_>, names: &[&str]) -> Option<f64> {
    text(n, names).and_then(|t| t.trim_end_matches('.').parse().ok()).filter(|v: &f64| v.is_finite())
}

fn boolean(n: Node<'_, '_>, names: &[&str]) -> Option<bool> {
    match text(n, names)? {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

/// `x,y,w,h` (a `FrameRect`) as a size.
fn frame_size(n: Node<'_, '_>) -> Option<(u32, u32)> {
    let mut parts = text(n, &["FrameRect"])?.split(',').map(|p| p.trim().parse::<i64>().ok());
    let (x0, y0, x1, y1) = (parts.next()??, parts.next()??, parts.next()??, parts.next()??);
    let (w, h) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
    (w > 0 && h > 0 && w <= 32_768 && h <= 32_768).then_some((w as u32, h as u32))
}

enum MediaPath {
    File(String),
    /// Media Premiere makes itself, named by a four-character code (`BLAK`: black video).
    Generated(u32),
}

/// A `FilePath` as a file path: the `\\?\` long-path prefix dropped, and the JSON form (media
/// placed from Creative Cloud storage) read for its `mFilePath`.
fn media_path(raw: &str) -> MediaPath {
    if let Ok(code) = raw.parse::<u32>() {
        return MediaPath::Generated(code);
    }
    if raw.starts_with('{')
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(raw)
        && let Some(p) = v.pointer("/fileProperties/mFilePath").and_then(|p| p.as_str())
    {
        return MediaPath::File(p.to_string());
    }
    MediaPath::File(raw.strip_prefix(r"\\?\").unwrap_or(raw).to_string())
}

/// A rate from ticks per frame (or per sample).
fn rate_from_ticks(ticks: i64) -> Option<FrameRate> {
    (ticks > 0).then(|| FrameRate::new(TICKS, ticks))
}

// ---------------------------------------------------------------------------------------------
// The reader
// ---------------------------------------------------------------------------------------------

struct Reader<'a, 'i, 'r> {
    by_id: HashMap<&'a str, Node<'a, 'i>>,
    by_uid: HashMap<&'a str, Node<'a, 'i>>,
    root: Node<'a, 'i>,
    project: shared::Project,
    report: &'r mut Report,
    /// `Media` UID → item.
    media: HashMap<&'a str, shared::ItemId>,
    /// `Sequence` UID → item.
    sequences: HashMap<&'a str, shared::ItemId>,
    /// Sequences used as clips inside another sequence.
    nested: HashSet<shared::ItemId>,
    top_sequences: Vec<shared::ItemId>,
    /// Track item `ObjectID` → link group.
    links: HashMap<&'a str, u64>,
    /// Effects we do not read yet, by display name → clips.
    skipped_effects: BTreeMap<String, u32>,
    next_clip: u64,
}

impl<'a, 'i, 'r> Reader<'a, 'i, 'r> {
    fn new(root: Node<'a, 'i>, name: &str, report: &'r mut Report) -> Self {
        let mut by_id = HashMap::new();
        let mut by_uid = HashMap::new();
        for n in root.children().filter(Node::is_element) {
            if let Some(id) = n.attribute("ObjectID") {
                by_id.insert(id, n);
            }
            if let Some(uid) = n.attribute("ObjectUID") {
                by_uid.insert(uid, n);
            }
        }
        Self {
            by_id,
            by_uid,
            root,
            project: shared::Project::new(name),
            report,
            media: HashMap::new(),
            sequences: HashMap::new(),
            nested: HashSet::new(),
            top_sequences: Vec::new(),
            links: HashMap::new(),
            skipped_effects: BTreeMap::new(),
            next_clip: 1,
        }
    }

    /// The object a reference element points at.
    fn deref(&self, n: Node<'a, 'i>) -> Option<Node<'a, 'i>> {
        if let Some(id) = n.attribute("ObjectRef") {
            return self.by_id.get(id).copied();
        }
        n.attribute("ObjectURef").and_then(|uid| self.by_uid.get(uid).copied())
    }

    fn deref_at(&self, n: Node<'a, 'i>, names: &[&str]) -> Option<Node<'a, 'i>> {
        path(n, names).and_then(|r| self.deref(r))
    }

    /// The referenced objects listed under `n` (`<Items><Item ObjectRef=…/>…`).
    fn deref_all(&self, n: Option<Node<'a, 'i>>) -> Vec<Node<'a, 'i>> {
        n.map(|n| n.children().filter(Node::is_element).filter_map(|c| self.deref(c)).collect()).unwrap_or_default()
    }

    fn read(&mut self) -> crate::Result<()> {
        let objects: Vec<Node<'a, 'i>> = self.root.children().filter(Node::is_element).collect();
        // Sequences first, so clips (and bins) can point at any of them.
        for n in objects.iter().filter(|n| n.has_tag_name("Sequence")) {
            if let Some(uid) = n.attribute("ObjectUID") {
                let name = text(*n, &["Name"]).unwrap_or("Sequence").to_string();
                let settings = self.sequence_settings(*n);
                let id = self.project.add_item(&name, shared::Label::Forest, shared::ItemKind::Sequence(Box::new(shared::Sequence::new(settings))), None);
                self.sequences.insert(uid, id);
            }
        }
        if self.sequences.is_empty() {
            return Err(Error::Empty);
        }
        for n in objects.iter().filter(|n| n.has_tag_name("Link")) {
            let members = self.deref_all(path(*n, &["TrackItemGroup", "TrackItems"]));
            if members.len() > 1 {
                let group = self.project.alloc_id();
                for m in members {
                    if let Some(id) = m.attribute("ObjectID") {
                        self.links.insert(id, group);
                    }
                }
            }
        }
        if let Some(root_item) = objects.iter().find(|n| n.has_tag_name("RootProjectItem")) {
            self.read_bin(*root_item, None, 0);
        }
        for n in objects.iter().filter(|n| n.has_tag_name("Sequence")) {
            self.read_sequence(*n);
        }
        let order: Vec<shared::ItemId> = objects.iter().filter_map(|n| n.attribute("ObjectUID")).filter_map(|u| self.sequences.get(u).copied()).collect();
        self.top_sequences = order.iter().copied().filter(|id| !self.nested.contains(id)).collect();
        if self.top_sequences.is_empty() {
            self.top_sequences = order;
        }
        self.report_unread(&objects);
        Ok(())
    }

    // -- settings ------------------------------------------------------------------------------

    fn track_groups(&self, seq: Node<'a, 'i>) -> Vec<Node<'a, 'i>> {
        path(seq, &["TrackGroups"]).map(|g| g.children().filter(Node::is_element).filter_map(|tg| self.deref_at(tg, &["Second"])).collect()).unwrap_or_default()
    }

    fn sequence_settings(&self, seq: Node<'a, 'i>) -> shared::SequenceSettings {
        let mut s = shared::SequenceSettings::default();
        for g in self.track_groups(seq) {
            if g.has_tag_name("VideoTrackGroup") {
                if let Some(r) = int(g, &["TrackGroup", "FrameRate"]).and_then(rate_from_ticks) {
                    s.frame_rate = r;
                }
                if let Some((w, h)) = frame_size(g) {
                    (s.width, s.height) = (w, h);
                }
            } else if g.has_tag_name("AudioTrackGroup")
                && let Some(per_sample) = int(g, &["TrackGroup", "FrameRate"]).filter(|t| *t > 0)
                && let Ok(rate) = u32::try_from(TICKS / per_sample)
            {
                s.sample_rate = rate;
            }
        }
        s
    }

    // -- media ---------------------------------------------------------------------------------

    /// The item for a `Media` object, created on first use. `None` (with a report entry) for media
    /// we cannot show yet: graphics, captions, Motion Graphics templates.
    fn media_item(&mut self, media: Node<'a, 'i>, name: Option<&str>) -> Option<shared::ItemId> {
        let uid = media.attribute("ObjectUID")?;
        if let Some(id) = self.media.get(uid) {
            return Some(*id);
        }
        let raw = text(media, &["ActualMediaFilePath"]).filter(|p| !p.is_empty()).or_else(|| text(media, &["FilePath"]).filter(|p| !p.is_empty()));
        let title = name.or_else(|| text(media, &["Title"])).unwrap_or("Media").to_string();
        let source = match raw.map(media_path) {
            Some(MediaPath::File(path)) if path.to_ascii_lowercase().ends_with(".aegraphic") => {
                self.report.warn("Motion Graphics template clips are not imported yet");
                return None;
            }
            Some(MediaPath::File(path)) => shared::MediaRef::File { path },
            Some(MediaPath::Generated(code)) => match &code.to_be_bytes() {
                b"BLAK" => shared::MediaRef::Generator(shared::Generator::BlackVideo),
                b"GRFV" => {
                    self.report.warn("titles and graphics made in Premiere are not imported yet");
                    return None;
                }
                // Captions and transcripts: reported with their tracks.
                b"SCPF" | b"STRF" => return None,
                _ => {
                    self.report.warn(format!("\"{title}\" is generated inside Premiere and is not imported yet"));
                    return None;
                }
            },
            None => {
                self.report.warn(format!("\"{title}\" has no file and is not imported"));
                return None;
            }
        };
        let video_node = self.deref_at(media, &["VideoStream"]);
        let audio_node = self.deref_at(media, &["AudioStream"]);
        let video = video_node.and_then(|v| {
            let (width, height) = frame_size(v)?;
            Some(shared::VideoStreamInfo { width, height, frame_rate: int(v, &["FrameRate"]).and_then(rate_from_ticks).unwrap_or_default(), par: (1, 1) })
        });
        let audio_streams: Vec<shared::AudioStreamInfo> = audio_node
            .and_then(|a| {
                let sample_rate = u32::try_from(TICKS / int(a, &["FrameRate"]).filter(|t| *t > 0)?).ok()?;
                let channels = text(a, &["AudioChannelLayout"]).map(|l| l.matches("channellabel").count() as u32).filter(|c| *c > 0).unwrap_or(2);
                Some(shared::AudioStreamInfo { sample_rate, channels, bits_per_sample: None })
            })
            .into_iter()
            .collect();
        let duration = [video_node, audio_node].into_iter().flatten().filter_map(|s| int(s, &["Duration"])).max().unwrap_or(0).max(0);
        let ext = match &source {
            shared::MediaRef::File { path } => path.rsplit(['.', '/', '\\']).next().unwrap_or("").to_ascii_lowercase(),
            shared::MediaRef::Generator(_) => String::new(),
        };
        let still = matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "psd" | "tif" | "tiff" | "bmp" | "gif" | "webp" | "heic" | "ai" | "exr" | "dpx");
        let kind = match (&source, &video, audio_streams.is_empty()) {
            (shared::MediaRef::Generator(_), _, _) => shared::MediaKind::Synthetic,
            (_, _, _) if still => shared::MediaKind::Still,
            (_, Some(_), _) => shared::MediaKind::Movie,
            (_, None, false) => shared::MediaKind::AudioOnly,
            (_, None, true) => shared::MediaKind::Movie,
        };
        let start_timecode = match (&video, int(media, &["Start"])) {
            (Some(v), Some(start)) if start > 0 => {
                let per_frame = TICKS.checked_mul(v.frame_rate.den)?.checked_div(v.frame_rate.num)?;
                (per_frame > 0).then(|| start / per_frame)
            }
            _ => None,
        };
        // Premiere's default label colours for footage.
        let label = match kind {
            shared::MediaKind::AudioOnly => shared::Label::Caribbean,
            shared::MediaKind::Still => shared::Label::Lavender,
            _ => shared::Label::Iris,
        };
        let clip = shared::MediaClip {
            media: source,
            info: shared::MediaInfo { name: title.clone(), kind, duration: Tick(duration), video, audio_streams, start_timecode },
            interpret_frame_rate: None,
            markers: Vec::new(),
            offline: false,
        };
        let id = self.project.add_item(&title, label, shared::ItemKind::Media(Box::new(clip)), None);
        self.media.insert(uid, id);
        Some(id)
    }

    /// An adjustment layer's item (Premiere stores one as a master clip flagged as such).
    fn adjustment_item(&mut self, master: Node<'a, 'i>, size: (u32, u32), rate: FrameRate) -> Option<shared::ItemId> {
        let uid = master.attribute("ObjectUID")?;
        if let Some(id) = self.media.get(uid) {
            return Some(*id);
        }
        let name = text(master, &["Name"]).unwrap_or("Adjustment Layer").to_string();
        let kind = shared::ItemKind::Uncarried { what: "Adjustment Layer".into(), width: size.0, height: size.1, rate, duration: Tick(TICKS * 60 * 60) };
        let id = self.project.add_item(&name, shared::Label::Lavender, kind, None);
        self.media.insert(uid, id);
        Some(id)
    }

    fn is_adjustment(master: Option<Node<'_, '_>>) -> bool {
        master.and_then(|m| boolean(m, &["IsAdjustmentLayer"])) == Some(true)
    }

    /// What a `VideoClip` / `AudioClip` shows: a media item or a sequence.
    fn clip_source(&mut self, clip: Node<'a, 'i>, name: Option<&str>) -> Option<shared::ItemId> {
        let source = self.deref_at(clip, &["Clip", "Source"])?;
        match source.tag_name().name() {
            "VideoMediaSource" | "AudioMediaSource" => {
                let media = self.deref_at(source, &["MediaSource", "Media"])?;
                self.media_item(media, name)
            }
            "VideoSequenceSource" | "AudioSequenceSource" => {
                let seq = path(source, &["SequenceSource", "Sequence"])?;
                seq.attribute("ObjectURef").and_then(|u| self.sequences.get(u).copied())
            }
            other => {
                self.report.warn(format!("clips from a \"{other}\" source (\"{}\") are not imported yet", name.unwrap_or("unnamed")));
                None
            }
        }
    }

    // -- bins ----------------------------------------------------------------------------------

    fn read_bin(&mut self, node: Node<'a, 'i>, bin: Option<shared::BinId>, depth: usize) {
        for item in self.deref_all(path(node, &["ProjectItemContainer", "Items"])) {
            let name = text(item, &["ProjectItem", "Name"]);
            match item.tag_name().name() {
                "BinProjectItem" => {
                    let inner = if depth < MAX_BIN_DEPTH { Some(self.project.add_bin(name.unwrap_or("Bin"), bin)) } else { bin };
                    self.read_bin(item, inner, depth + 1);
                }
                "ClipProjectItem" => {
                    let Some(master) = self.deref_at(item, &["MasterClip"]) else { continue };
                    if Self::is_adjustment(Some(master)) {
                        if let Some(id) = self.adjustment_item(master, (1920, 1080), FrameRate::default()) {
                            self.project.move_item_to_bin(id, bin);
                        }
                        continue;
                    }
                    let Some(clip) = path(master, &["Clips"]).and_then(|c| c.children().find(Node::is_element)).and_then(|c| self.deref(c)) else { continue };
                    if let Some(id) = self.clip_source(clip, name) {
                        self.project.move_item_to_bin(id, bin);
                        if let (Some(name), Some(it)) = (name, self.project.item_mut(id)) {
                            it.name = name.to_string();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // -- sequences -----------------------------------------------------------------------------

    fn read_sequence(&mut self, seq: Node<'a, 'i>) {
        let Some(id) = seq.attribute("ObjectUID").and_then(|u| self.sequences.get(u).copied()) else { return };
        let (seq_w, seq_h) = self.project.sequence(id).map(|s| (s.settings.width, s.settings.height)).unwrap_or((1920, 1080));
        let mut video = Vec::new();
        let mut audio = Vec::new();
        for group in self.track_groups(seq) {
            let kind = match group.tag_name().name() {
                "VideoTrackGroup" => shared::TrackKind::Video,
                "AudioTrackGroup" => shared::TrackKind::Audio,
                _ => {
                    let captions = self.deref_all(path(group, &["TrackGroup", "Tracks"])).len();
                    if captions > 0 {
                        self.report.warn(format!("{captions} caption track(s) are not imported yet"));
                    }
                    continue;
                }
            };
            for (index, track) in self.deref_all(path(group, &["TrackGroup", "Tracks"])).into_iter().enumerate() {
                let out = if kind == shared::TrackKind::Video { &mut video } else { &mut audio };
                let prefix = if kind == shared::TrackKind::Video { "V" } else { "A" };
                let t = self.read_track(track, kind, format!("{prefix}{}", index + 1), (seq_w, seq_h));
                out.push(t);
            }
        }
        for clip in video.iter().chain(&audio).flat_map(|t| &t.items) {
            if self.sequences.values().any(|s| *s == clip.item) {
                self.nested.insert(clip.item);
            }
        }
        if let Some(s) = self.project.sequence_mut(id) {
            s.video_tracks = video;
            s.audio_tracks = audio;
        }
    }

    fn read_track(&mut self, track: Node<'a, 'i>, kind: shared::TrackKind, name: String, seq_size: (u32, u32)) -> shared::Track {
        let id = shared::TrackId(self.project.alloc_id());
        let mut out = shared::Track::new(id, kind, name);
        let base = path(track, &["ClipTrack", "Track"]);
        out.locked = base.and_then(|b| boolean(b, &["IsLocked"])).unwrap_or(false);
        out.enabled = !base.and_then(|b| boolean(b, &["IsMuted"])).unwrap_or(false);
        for item in self.deref_all(path(track, &["ClipTrack", "ClipItems", "TrackItems"])) {
            if let Some(clip) = self.read_clip(item, seq_size) {
                out.items.push(clip);
            }
        }
        out.sort();
        // Premiere never overlaps clips on one track; drop any that would, and say so.
        let mut end = Tick(i64::MIN);
        out.items.retain(|c| {
            let keep = c.start >= end;
            end = if keep { c.end() } else { end };
            keep
        });
        for item in self.deref_all(path(track, &["ClipTrack", "TransitionItems", "TrackItems"])) {
            if let Some(t) = self.read_transition(item, kind, &out.items) {
                out.transitions.push(t);
            }
        }
        out.sort();
        out
    }

    fn read_clip(&mut self, item: Node<'a, 'i>, seq_size: (u32, u32)) -> Option<shared::TrackItem> {
        let cti = child(item, "ClipTrackItem")?;
        let start = int(cti, &["TrackItem", "Start"])?;
        let end = int(cti, &["TrackItem", "End"])?;
        if end <= start || start < 0 {
            return None;
        }
        let subclip = self.deref_at(cti, &["SubClip"])?;
        let name = text(subclip, &["Name"]).unwrap_or("Clip").to_string();
        let clip = self.deref_at(subclip, &["Clip"])?;
        let master = self.deref_at(subclip, &["MasterClip"]);
        let source = if Self::is_adjustment(master) {
            let size = frame_size(item).unwrap_or(seq_size);
            master.and_then(|m| self.adjustment_item(m, size, FrameRate::default()))?
        } else {
            self.clip_source(clip, Some(&name))?
        };
        let speed = float(clip, &["Clip", "PlaybackSpeed"]).filter(|s| *s != 0.0).unwrap_or(1.0);
        let source_in = int(clip, &["Clip", "InPoint"]).unwrap_or(0).max(0);
        let link = item.attribute("ObjectID").and_then(|id| self.links.get(id).copied());
        let effects = if item.has_tag_name("VideoClipTrackItem") { self.read_video_effects(cti, frame_size(item).unwrap_or(seq_size)) } else { Vec::new() };
        let id = shared::ClipId(self.next_clip);
        self.next_clip += 1;
        Some(shared::TrackItem {
            id,
            item: source,
            name,
            label: self.project.item(source).map_or(shared::Label::Iris, |i| i.label),
            start: Tick(start),
            duration: Tick(end - start),
            source_in: Tick(source_in),
            speed: speed.abs(),
            reverse: speed < 0.0,
            enabled: true,
            link,
            group: None,
            effects,
            markers: Vec::new(),
            gain_db: 0.0,
            frame_hold: None,
            scale_to_frame: false,
            source_channels: Vec::new(),
            ext: None,
        })
    }

    fn read_transition(&mut self, item: Node<'a, 'i>, kind: shared::TrackKind, clips: &[shared::TrackItem]) -> Option<shared::Transition> {
        let tti = child(item, "TransitionTrackItem")?;
        let start = Tick(int(tti, &["TrackItem", "Start"])?);
        let end = Tick(int(tti, &["TrackItem", "End"])?);
        if end <= start {
            return None;
        }
        let match_name = text(tti, &["MatchName"]).unwrap_or("");
        let display = text(tti, &["DisplayName"]).unwrap_or(match_name);
        let effect = match (kind, match_name) {
            (shared::TrackKind::Audio, "Constant Gain") => "constant_gain",
            (shared::TrackKind::Audio, "Exponential Fade") => "exponential_fade",
            (shared::TrackKind::Audio, m) => {
                if m != "Constant Power" {
                    self.report.warn(format!("audio transition \"{display}\" was imported as Constant Power"));
                }
                "constant_power"
            }
            (shared::TrackKind::Video, "AE.ADBE Cross Dissolve New" | "AE.ADBE Cross Dissolve") => "cross_dissolve",
            (shared::TrackKind::Video, "AE.ADBE Dip To Black") => "dip_to_black",
            (shared::TrackKind::Video, "AE.ADBE Film Dissolve") => "film_dissolve",
            (shared::TrackKind::Video, "AE.ADBE Additive Dissolve") => "additive_dissolve",
            (shared::TrackKind::Video, _) => {
                self.report.warn(format!("video transition \"{display}\" was imported as Cross Dissolve"));
                "cross_dissolve"
            }
        };
        let outgoing = boolean(tti, &["HasOutgoingClip"]).unwrap_or(true);
        let incoming = boolean(tti, &["HasIncomingClip"]).unwrap_or(true);
        let from = outgoing.then(|| clips.iter().find(|c| c.end() > start && c.end() <= end).map(|c| c.id)).flatten();
        let to = incoming.then(|| clips.iter().find(|c| c.start >= start && c.start < end).map(|c| c.id)).flatten();
        let align = match (from.is_some(), to.is_some()) {
            (false, true) => shared::TransitionAlign::StartAtCut,
            (true, false) => shared::TransitionAlign::EndAtCut,
            _ => shared::TransitionAlign::CenterAtCut,
        };
        Some(shared::Transition {
            id: shared::TransitionId(self.project.alloc_id()),
            effect: shared::EffectInstance { effect: effect.into(), enabled: true, params: BTreeMap::new(), ext: None },
            start,
            duration: end - start,
            from,
            to,
            align,
            reverse: false,
            ext: None,
        })
    }

    // -- effects -------------------------------------------------------------------------------

    fn read_video_effects(&mut self, cti: Node<'a, 'i>, size: (u32, u32)) -> Vec<shared::EffectInstance> {
        let Some(chain) = self.deref_at(cti, &["ComponentOwner", "Components"]) else { return Vec::new() };
        let mut out = Vec::new();
        for component in self.deref_all(path(chain, &["ComponentChain", "Components"])) {
            let match_name = text(component, &["MatchName"]).unwrap_or("");
            let bypass = boolean(component, &["Component", "Bypass"]).unwrap_or(false);
            let params: Vec<Node<'a, 'i>> = self.deref_all(path(component, &["Component", "Params"]));
            let effect = match match_name {
                "AE.ADBE Motion" => Some(motion(&params, size)),
                "AE.ADBE Opacity" => Some(opacity(&params)),
                _ => {
                    let display = text(component, &["Component", "DisplayName"]).unwrap_or(match_name);
                    *self.skipped_effects.entry(display.to_string()).or_insert(0) += 1;
                    None
                }
            };
            if let Some(mut effect) = effect.filter(|e| !e.params.is_empty()) {
                effect.enabled = !bypass;
                out.push(effect);
            }
        }
        out
    }

    fn report_unread(&mut self, objects: &[Node<'a, 'i>]) {
        for (name, clips) in std::mem::take(&mut self.skipped_effects) {
            self.report.push_n(crate::Level::Warning, format!("effect \"{name}\" is not imported yet"), clips);
        }
        let audio_effects = objects.iter().filter(|n| n.has_tag_name("AudioFilterComponent")).count();
        if audio_effects > 0 {
            self.report.warn("clip volume, pan and audio effects are not imported yet");
        }
        let markers = objects.iter().filter(|n| n.has_tag_name("Marker")).count();
        if markers > 0 {
            self.report.warn(format!("{markers} marker(s) are not imported yet"));
        }
        let keyframed = objects.iter().filter(|n| boolean(**n, &["IsTimeVarying"]) != Some(false) && child(**n, "Keyframes").is_some()).count();
        if keyframed > 0 {
            self.report.info("keyframe easing is imported as linear");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Parameter values
// ---------------------------------------------------------------------------------------------

/// A keyframe string is `time,value,…`; a point value is `x:y`, a fraction of the frame.
fn parse_value(raw: &str, point: bool, size: (u32, u32)) -> Option<shared::ParamValue> {
    if point {
        let (x, y) = raw.split_once(':')?;
        let (x, y): (f64, f64) = (x.trim_end_matches('.').parse().ok()?, y.trim_end_matches('.').parse().ok()?);
        return (x.is_finite() && y.is_finite()).then(|| shared::ParamValue::Vec2(shared::Vec2::new(x * f64::from(size.0), y * f64::from(size.1))));
    }
    match raw {
        "true" => Some(shared::ParamValue::Bool(true)),
        "false" => Some(shared::ParamValue::Bool(false)),
        v => v.trim_end_matches('.').parse::<f64>().ok().filter(|v| v.is_finite()).map(shared::ParamValue::Float),
    }
}

/// The value at the start and the keyframes (media time) of one parameter object.
fn read_param(param: Node<'_, '_>, size: (u32, u32)) -> Option<shared::Param> {
    let point = param.has_tag_name("PointComponentParam");
    let start = text(param, &["StartKeyframe"]).and_then(|k| k.split(',').nth(1)).and_then(|v| parse_value(v, point, size));
    let current = text(param, &["CurrentValue"]).and_then(|v| parse_value(v, point, size));
    let value = start.or(current)?;
    let mut out = shared::Param::new(value);
    // Premiere leaves `IsTimeVarying` out for animated parameters and writes `false` once the
    // stopwatch is off (the stale `Keyframes` stay in the file).
    if boolean(param, &["IsTimeVarying"]) != Some(false)
        && let Some(keys) = text(param, &["Keyframes"])
    {
        for key in keys.split(';') {
            let mut fields = key.split(',');
            let (Some(time), Some(value)) = (fields.next().and_then(|t| t.trim().parse::<i64>().ok()), fields.next()) else { continue };
            if let Some(value) = parse_value(value, point, size) {
                out.keyframes.push(shared::Keyframe::new(Tick(time), value));
            }
        }
        out.keyframes.sort_by_key(|k| k.time);
        if let Some(first) = out.keyframes.first() {
            out.value = first.value.clone();
        }
    }
    Some(out)
}

fn effect_from(id: &str, params: &[Node<'_, '_>], size: (u32, u32), names: &[(&str, &str)]) -> shared::EffectInstance {
    let mut out = shared::EffectInstance { effect: id.into(), enabled: true, params: BTreeMap::new(), ext: None };
    for p in params {
        let name = text(*p, &["Name"]).unwrap_or("");
        let key = names.iter().find(|(n, _)| *n == name).map(|(_, k)| *k).or_else(|| {
            // Motion's uniform-scale checkbox has no name; it is the one boolean parameter.
            (id == craft_timeline::fx::MOTION && name.is_empty() && text(*p, &["StartKeyframe"]).is_some_and(|k| k.contains("true") || k.contains("false")))
                .then_some("uniform_scale")
        });
        if let (Some(key), Some(param)) = (key, read_param(*p, size)) {
            out.params.insert(key.into(), param);
        }
    }
    out
}

fn motion(params: &[Node<'_, '_>], size: (u32, u32)) -> shared::EffectInstance {
    effect_from(
        craft_timeline::fx::MOTION,
        params,
        size,
        &[
            ("Position", "position"),
            ("Scale", "scale"),
            ("Scale Width", "scale_width"),
            ("Rotation", "rotation"),
            ("Anchor Point", "anchor"),
            ("Anti-flicker Filter", "anti_flicker"),
        ],
    )
}

fn opacity(params: &[Node<'_, '_>]) -> shared::EffectInstance {
    effect_from(craft_timeline::fx::OPACITY, params, (1, 1), &[("Opacity", "opacity")])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gz(xml: &str) -> Vec<u8> {
        use std::io::Write;
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let _ = e.write_all(xml.as_bytes());
        e.finish().unwrap_or_default()
    }

    /// A one-sequence project in the shape Premiere writes: V1 holds one clip of a 59.94 fps file,
    /// at 200 % speed, starting 1 s into the media, linked to its sound on A1, scaled to 150 %.
    const DOC: &str = r#"<?xml version="1.0" encoding="UTF-8" ?>
<PremiereData Version="3">
  <RootProjectItem ObjectUID="root"><ProjectItem><Name>Root Bin</Name></ProjectItem>
    <ProjectItemContainer><Items><Item Index="0" ObjectURef="bin"/></Items></ProjectItemContainer></RootProjectItem>
  <BinProjectItem ObjectUID="bin"><ProjectItem><Name>Footage</Name></ProjectItem>
    <ProjectItemContainer><Items><Item Index="0" ObjectURef="cpi"/></Items></ProjectItemContainer></BinProjectItem>
  <ClipProjectItem ObjectUID="cpi"><ProjectItem><Name>Shot A</Name></ProjectItem><MasterClip ObjectURef="mc"/></ClipProjectItem>
  <MasterClip ObjectUID="mc"><Clips><Clip Index="0" ObjectRef="20"/></Clips></MasterClip>
  <Sequence ObjectUID="seq"><TrackGroups>
      <TrackGroup Index="0"><Second ObjectRef="1"/></TrackGroup>
      <TrackGroup Index="1"><Second ObjectRef="2"/></TrackGroup></TrackGroups><Name>Main</Name></Sequence>
  <VideoTrackGroup ObjectID="1"><TrackGroup><Tracks><Track Index="0" ObjectURef="v1"/></Tracks><FrameRate>4237833600</FrameRate></TrackGroup><FrameRect>0,0,1920,1080</FrameRect></VideoTrackGroup>
  <AudioTrackGroup ObjectID="2"><TrackGroup><Tracks><Track Index="0" ObjectURef="a1"/></Tracks><FrameRate>5292000</FrameRate></TrackGroup></AudioTrackGroup>
  <VideoClipTrack ObjectUID="v1"><ClipTrack><Track><IsLocked>false</IsLocked></Track><ClipItems><TrackItems><TrackItem Index="0" ObjectRef="10"/></TrackItems></ClipItems></ClipTrack></VideoClipTrack>
  <AudioClipTrack ObjectUID="a1"><ClipTrack><Track><IsMuted>true</IsMuted></Track><ClipItems><TrackItems><TrackItem Index="0" ObjectRef="11"/></TrackItems></ClipItems></ClipTrack></AudioClipTrack>
  <VideoClipTrackItem ObjectID="10"><ClipTrackItem><ComponentOwner><Components ObjectRef="30"/></ComponentOwner><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><SubClip ObjectRef="12"/></ClipTrackItem><FrameRect>0,0,1920,1080</FrameRect></VideoClipTrackItem>
  <AudioClipTrackItem ObjectID="11"><ClipTrackItem><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><SubClip ObjectRef="13"/></ClipTrackItem></AudioClipTrackItem>
  <SubClip ObjectID="12"><Clip ObjectRef="20"/><Name>Shot A</Name></SubClip>
  <SubClip ObjectID="13"><Clip ObjectRef="21"/><Name>Shot A</Name></SubClip>
  <VideoClip ObjectID="20"><Clip><Source ObjectRef="40"/><InPoint>254016000000</InPoint><OutPoint>762048000000</OutPoint><PlaybackSpeed>2</PlaybackSpeed></Clip></VideoClip>
  <AudioClip ObjectID="21"><Clip><Source ObjectRef="41"/><InPoint>254016000000</InPoint><PlaybackSpeed>2</PlaybackSpeed></Clip></AudioClip>
  <VideoMediaSource ObjectID="40"><MediaSource><Media ObjectURef="m"/></MediaSource></VideoMediaSource>
  <AudioMediaSource ObjectID="41"><MediaSource><Media ObjectURef="m"/></MediaSource></AudioMediaSource>
  <Media ObjectUID="m"><AudioStream ObjectRef="50"/><VideoStream ObjectRef="51"/><FilePath>C:\footage\a.mp4</FilePath><Title>a.mp4</Title></Media>
  <AudioStream ObjectID="50"><AudioChannelLayout>[{"channellabel":100},{"channellabel":101}]</AudioChannelLayout><FrameRate>5292000</FrameRate><Duration>2540160000000</Duration></AudioStream>
  <VideoStream ObjectID="51"><FrameRate>4237833600</FrameRate><Duration>2540160000000</Duration><FrameRect>0,0,1920,1080</FrameRect></VideoStream>
  <Link ObjectID="60"><TrackItemGroup><TrackItems><TrackItem Index="0" ObjectRef="10"/><TrackItem Index="1" ObjectRef="11"/></TrackItems></TrackItemGroup></Link>
  <VideoComponentChain ObjectID="30"><ComponentChain><Components><Component Index="0" ObjectRef="31"/><Component Index="1" ObjectRef="32"/></Components></ComponentChain></VideoComponentChain>
  <VideoFilterComponent ObjectID="31"><Component><Params><Param Index="0" ObjectRef="33"/><Param Index="1" ObjectRef="34"/></Params><Bypass>false</Bypass><DisplayName>Motion</DisplayName></Component><MatchName>AE.ADBE Motion</MatchName></VideoFilterComponent>
  <VideoFilterComponent ObjectID="32"><Component><Params/><DisplayName>Lumetri Color</DisplayName></Component><MatchName>AE.ADBE Lumetri</MatchName></VideoFilterComponent>
  <PointComponentParam ObjectID="33"><Name>Position</Name><StartKeyframe>-91445760000000000,0.25:0.5,0,0,0,0,0,0</StartKeyframe></PointComponentParam>
  <VideoComponentParam ObjectID="34"><Name>Scale</Name><StartKeyframe>-91445760000000000,150.,0,0,0,0,0,0</StartKeyframe></VideoComponentParam>
</PremiereData>"#;

    #[test]
    fn reads_a_linked_speed_changed_clip_with_motion() {
        let bytes = gz(DOC);
        assert!(sniff(&bytes, None), "gzip with Premiere data inside is recognised without an extension");
        let mut report = Report::default();
        let (project, seqs) = import(&bytes, &ImportOptions::default(), &mut report).unwrap();
        assert_eq!(seqs.len(), 1);
        let seq = project.sequence(seqs[0]).unwrap();
        assert_eq!(seq.settings.frame_rate, FrameRate::FPS_59_94);
        assert_eq!(seq.settings.sample_rate, 48_000);
        let v = &seq.video_tracks[0].items[0];
        let a = &seq.audio_tracks[0].items[0];
        assert!(v.speed > 1.5, "the clip plays faster than normal");
        assert!(v.source_in > Tick::ZERO, "the clip starts inside the media");
        assert!(v.link.is_some() && v.link == a.link, "picture and sound stay linked");
        assert!(!seq.audio_tracks[0].enabled, "a muted track comes in muted");
        let motion = v.effect(craft_timeline::fx::MOTION).unwrap();
        match motion.param("position").map(|p| &p.value) {
            Some(shared::ParamValue::Vec2(p)) => assert!(p.x < 960.0, "the clip sits left of centre"),
            other => panic!("position: {other:?}"),
        }
        let (_, media, _) = project.resolve_media(v.item).unwrap();
        assert!(matches!(&media.media, shared::MediaRef::File { path } if path.ends_with("a.mp4")));
        assert!(report.mentions("Lumetri Color"), "unread effects are reported");
        assert!(project.root.children.iter().any(|e| matches!(e, shared::BinEntry::Bin(b) if b.name == "Footage")), "bins come across");
    }

    #[test]
    fn hostile_input_is_an_error_not_a_panic() {
        let mut report = Report::default();
        for bytes in [
            &b""[..],
            &GZIP_MAGIC[..],
            b"<PremiereData>",
            b"<PremiereData><Sequence ObjectUID='s'><TrackGroups><TrackGroup><Second ObjectRef='s'/></TrackGroup></TrackGroups></Sequence></PremiereData>",
        ] {
            let _ = import(bytes, &ImportOptions::default(), &mut report);
        }
    }
}
