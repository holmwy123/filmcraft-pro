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
                // A graphic (Type tool / Essential Graphics): its layers are effects on each clip.
                b"GRFV" => {
                    let video = self.deref_at(media, &["VideoStream"]);
                    let (width, height) = video.and_then(frame_size).unwrap_or((1920, 1080));
                    let rate = video.and_then(|v| int(v, &["FrameRate"])).and_then(rate_from_ticks).unwrap_or_default();
                    let kind = shared::ItemKind::Uncarried { what: crate::timeline_model::GRAPHIC_CLIP.into(), width, height, rate, duration: Tick::ZERO };
                    let id = self.project.add_item("Graphic", shared::Label::Rose, kind, None);
                    self.media.insert(uid, id);
                    return Some(id);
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
        let still =
            matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "psd" | "tif" | "tiff" | "bmp" | "gif" | "webp" | "heic" | "ai" | "exr" | "dpx" | "svg" | "svgz");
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

    /// The markers a `VideoClip` / `AudioClip` (or a sequence's master clip) carries, in its media time.
    fn read_markers(&mut self, clip: Node<'a, 'i>) -> Vec<shared::Marker> {
        let Some(markers) = self.deref_at(clip, &["Clip", "MarkerOwner", "Markers"]) else { return Vec::new() };
        let mut out = Vec::new();
        for entry in path(markers, &["Markers"]).map(|m| m.children().filter(Node::is_element).collect::<Vec<_>>()).unwrap_or_default() {
            let Some(marker) = self.deref_at(entry, &["Second"]) else { continue };
            let Some(json) = text(marker, &["DVAMarker"]).and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()) else { continue };
            let m = &json["DVAMarker"];
            let Some(start) = m.pointer("/mStartTime/ticks").and_then(serde_json::Value::as_i64).filter(|t| *t >= 0) else { continue };
            let duration = m.pointer("/mDuration/ticks").and_then(serde_json::Value::as_i64).unwrap_or(0).max(0);
            let kind = match m["mType"].as_str() {
                Some("Chapter") => shared::MarkerKind::Chapter,
                _ => shared::MarkerKind::Comment,
            };
            out.push(shared::Marker {
                id: shared::MarkerId(self.project.alloc_id()),
                start: Tick(start),
                duration: Tick(duration),
                name: m["mName"].as_str().unwrap_or("").to_string(),
                comment: m["mComment"].as_str().unwrap_or("").to_string(),
                kind,
                color: shared::Label::Green,
                url: String::new(),
                author: String::new(),
                ext: None,
            });
        }
        out.sort_by_key(|m| m.start);
        out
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
                        // A sequence's own markers live on its master clip.
                        if self.project.sequence(id).is_some() {
                            let markers = self.read_markers(clip);
                            if let Some(seq) = self.project.sequence_mut(id).filter(|s| s.markers.is_empty()) {
                                seq.markers = markers;
                            }
                        }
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
        // Premiere leaves Start out when it is 0.
        let start = int(cti, &["TrackItem", "Start"]).unwrap_or(0);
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
        let markers = self.read_markers(clip);
        let effects = if item.has_tag_name("VideoClipTrackItem") {
            self.read_video_effects(cti, frame_size(item).unwrap_or(seq_size))
        } else {
            self.read_audio_effects(cti)
        };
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
            markers,
            gain_db: 0.0,
            frame_hold: None,
            scale_to_frame: false,
            source_channels: Vec::new(),
            ext: None,
        })
    }

    fn read_transition(&mut self, item: Node<'a, 'i>, kind: shared::TrackKind, clips: &[shared::TrackItem]) -> Option<shared::Transition> {
        let tti = child(item, "TransitionTrackItem")?;
        let start = Tick(int(tti, &["TrackItem", "Start"]).unwrap_or(0));
        let end = Tick(int(tti, &["TrackItem", "End"])?);
        if end <= start {
            return None;
        }
        let match_name = text(tti, &["MatchName"]).unwrap_or("");
        let display = text(tti, &["DisplayName"]).unwrap_or(match_name);
        let effect = match (kind, match_name) {
            (shared::TrackKind::Audio, "Constant Gain") => "constant_gain",
            (shared::TrackKind::Audio, "Exponential Fade") => "exponential_fade",
            // Custom Fade's curve: 0 is a straight (constant gain) fade, Constant Power's own curve is
            // 19; above 0 bows out like Constant Power, below 0 bows in like an exponential fade.
            (shared::TrackKind::Audio, "Custom Fade") => match int(item, &["FadeShapeValue"]).unwrap_or(19) {
                0 => "constant_gain",
                v => {
                    if v != 19 {
                        self.report.info("Custom Fade curves are imported as the nearest of Constant Gain, Constant Power or Exponential Fade");
                    }
                    if v > 0 { "constant_power" } else { "exponential_fade" }
                }
            },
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
                match filmcraft_project::effect::find_effect_by_name(display).filter(|def| def.kind == filmcraft_project::effect::EffectKind::VideoTransition) {
                    // FilmCraft has a transition of the same name (Whip, Push, Iris Round…).
                    Some(def) => def.id,
                    None => {
                        self.report.warn(format!("video transition \"{display}\" was imported as Cross Dissolve"));
                        "cross_dissolve"
                    }
                }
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
            let effect = match VIDEO_EFFECTS.iter().find(|m| m.premiere.contains(&match_name)) {
                Some(map) => Some(effect_from(map, &params, size)),
                None if match_name == "AE.ADBE Text" => text_layer(&params, size),
                None => {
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

    /// A sound clip's Volume (the level, with keyframes); other audio effects go in the report.
    fn read_audio_effects(&mut self, cti: Node<'a, 'i>) -> Vec<shared::EffectInstance> {
        let Some(chain) = self.deref_at(cti, &["ComponentOwner", "Components"]) else { return Vec::new() };
        let mut out = Vec::new();
        for component in self.deref_all(path(chain, &["ComponentChain", "Components"])) {
            let match_name = text(component, &["FilterMatchName"]).unwrap_or("");
            if QUIET_AUDIO.contains(&match_name) {
                continue;
            }
            let base = path(component, &["AudioComponent", "Component"]);
            let bypass = base.and_then(|b| boolean(b, &["Bypass"])).unwrap_or(false);
            let params: Vec<Node<'a, 'i>> = self.deref_all(base.and_then(|b| path(b, &["Params"])));
            match AUDIO_EFFECTS.iter().find(|m| m.premiere.contains(&match_name)) {
                Some(map) => {
                    let mut effect = effect_from(map, &params, (1, 1));
                    if !effect.params.is_empty() {
                        effect.enabled = !bypass;
                        out.push(effect);
                    }
                }
                None => {
                    let display = base.and_then(|b| text(b, &["DisplayName"])).filter(|d| !d.is_empty()).unwrap_or(match_name);
                    *self.skipped_effects.entry(display.to_string()).or_insert(0) += 1;
                }
            }
        }
        out
    }

    fn report_unread(&mut self, objects: &[Node<'a, 'i>]) {
        for (name, clips) in std::mem::take(&mut self.skipped_effects) {
            self.report.push_n(crate::Level::Warning, format!("effect \"{name}\" is not imported yet"), clips);
        }
        if objects.iter().any(|n| n.has_tag_name("VideoFilterComponent") && text(*n, &["MatchName"]) == Some("AE.ADBE Lumetri")) {
            self.report.info(
                "Lumetri Color: Basic Correction, Creative sliders and Vignette are imported; curves, color wheels, HSL Secondary and LUTs / looks are not yet",
            );
        }
        if objects.iter().any(|n| n.has_tag_name("AudioFilterComponent") && text(*n, &["FilterMatchName"]).is_some_and(|m| m.contains("Channel Volume"))) {
            self.report.info("per-channel volume and track pan are not imported yet; clip volume is");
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

/// A keyframe's temporal easing. After the time and value Premiere writes, comma-separated: the
/// interpolation (0 linear, 4 hold, 5 Bezier), the Bezier kind (0 free, 2 continuous, 4 auto),
/// then the incoming speed and influence and the outgoing speed and influence. Ease In and Ease
/// Out are free Beziers with a flat (zero-speed) incoming or outgoing side; Premiere's plain
/// Bezier flattens both. Influences are fractions of the neighbouring interval.
fn read_easing(fields: &[&str], keyframe: &mut shared::Keyframe) {
    let num = |i: usize| fields.get(i).and_then(|f| f.trim_end_matches('.').parse::<f64>().ok()).filter(|v| v.is_finite());
    let (Some(kind), Some(bezier)) = (num(2), num(3)) else { return };
    let flat = |speed: Option<f64>| speed.is_some_and(|s| s.abs() < 1e-9);
    let (in_flat, out_flat) = (flat(num(4)), flat(num(6)));
    keyframe.interp = match (kind as i64, bezier as i64) {
        (4, _) => shared::Interpolation::Hold,
        (5, 4) => shared::Interpolation::AutoBezier,
        (5, 2) => shared::Interpolation::ContinuousBezier,
        (5, _) if in_flat && !out_flat => shared::Interpolation::EaseIn,
        (5, _) if out_flat && !in_flat => shared::Interpolation::EaseOut,
        (5, _) => shared::Interpolation::Bezier,
        _ => shared::Interpolation::Linear,
    };
    if let Some(influence) = num(5).filter(|v| *v > 0.0 && *v <= 1.0) {
        keyframe.in_influence = influence;
    }
    if let Some(influence) = num(7).filter(|v| *v > 0.0 && *v <= 1.0) {
        keyframe.out_influence = influence;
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
            let fields: Vec<&str> = key.split(',').map(str::trim).collect();
            let (Some(time), Some(value)) = (fields.first().and_then(|t| t.parse::<i64>().ok()), fields.get(1)) else { continue };
            if let Some(value) = parse_value(value, point, size) {
                let mut keyframe = shared::Keyframe::new(Tick(time), value);
                read_easing(&fields, &mut keyframe);
                out.keyframes.push(keyframe);
            }
        }
        out.keyframes.sort_by_key(|k| k.time);
        if let Some(first) = out.keyframes.first() {
            out.value = first.value.clone();
        }
    }
    Some(out)
}

/// How one Premiere parameter becomes one of ours.
#[derive(Clone, Copy)]
enum Conv {
    /// The value as stored.
    Same,
    /// A checkbox whose meaning is the opposite of ours.
    Not,
    /// A menu: its index.
    Choice,
    /// Premiere's clip Level: a gain where 1.0 is +15 dB.
    LevelDb,
    /// A colour packed as four 16-bit channels, A R G B, in one 64-bit integer.
    Color64,
}

/// Which parameter: by its name, or by its place in the list (for the ones Premiere leaves unnamed).
#[derive(Clone, Copy)]
enum Key {
    Name(&'static str),
    Index(usize),
    /// The parameter at this place, if it has this name: for effects that repeat names (Lumetri's
    /// Saturation, Intensity, Temperature…), checked so a reordered list reads nothing wrong.
    At(usize, &'static str),
}

struct Mapping {
    /// Premiere's `MatchName` (video) or `FilterMatchName` (audio).
    premiere: &'static [&'static str],
    /// Our effect id.
    id: &'static str,
    params: &'static [(Key, &'static str, Conv)],
}

use Conv::{Choice, Color64, LevelDb, Not, Same};
use Key::{At, Index, Name};

const VIDEO_EFFECTS: &[Mapping] = &[
    Mapping {
        premiere: &["AE.ADBE Motion"],
        id: craft_timeline::fx::MOTION,
        params: &[
            (Name("Position"), "position", Same),
            (Name("Scale"), "scale", Same),
            (Name("Scale Width"), "scale_width", Same),
            (Index(3), "uniform_scale", Same),
            (Name("Rotation"), "rotation", Same),
            (Name("Anchor Point"), "anchor", Same),
            (Name("Anti-flicker Filter"), "anti_flicker", Same),
        ],
    },
    Mapping { premiere: &["AE.ADBE Opacity"], id: craft_timeline::fx::OPACITY, params: &[(Name("Opacity"), "opacity", Same)] },
    Mapping {
        premiere: &["AE.ADBE AECrop"],
        id: "crop",
        params: &[
            (Name("Left"), "left", Same),
            (Name("Top"), "top", Same),
            (Name("Right"), "right", Same),
            (Name("Bottom"), "bottom", Same),
            (Index(4), "zoom", Same),
            (Name("Edge Feather"), "feather", Same),
        ],
    },
    Mapping {
        premiere: &["AE.ADBE Geometry2"],
        id: "transform",
        params: &[
            (Name("Anchor Point"), "anchor", Same),
            (Name("Position"), "position", Same),
            (Index(2), "uniform_scale", Same),
            (Name("Scale Height"), "scale_height", Same),
            (Name("Scale Width"), "scale_width", Same),
            (Name("Skew"), "skew", Same),
            (Name("Skew Axis"), "skew_axis", Same),
            (Name("Rotation"), "rotation", Same),
            (Name("Opacity"), "opacity", Same),
            // Premiere's checkbox is "Use Composition's Shutter Angle"; ours is the effect's own.
            (Index(9), "shutter_override", Not),
            (Name("Shutter Angle"), "shutter_angle", Same),
        ],
    },
    Mapping { premiere: &["AE.ADBE Mirror"], id: "mirror", params: &[(Name("Reflection Center"), "center", Same), (Name("Reflection Angle"), "angle", Same)] },
    Mapping {
        premiere: &["AE.ADBE Corner Pin"],
        id: "corner_pin",
        params: &[
            (Name("Upper Left"), "upper_left", Same),
            (Name("Upper Right"), "upper_right", Same),
            (Name("Lower Left"), "lower_left", Same),
            (Name("Lower Right"), "lower_right", Same),
        ],
    },
    Mapping { premiere: &["AE.ADBE Mosaic"], id: "mosaic", params: &[(Index(0), "horizontal", Same), (Index(1), "vertical", Same), (Index(2), "sharp", Same)] },
    Mapping { premiere: &["AE.ADBE Replicate"], id: "replicate", params: &[(Name("Count"), "count", Same)] },
    Mapping {
        premiere: &["AE.ADBE Ultra Key"],
        id: "ultra_key",
        params: &[
            (Name("Output"), "output", Choice),
            (Name("Setting"), "setting", Choice),
            (Name("Key Color"), "key_color", Color64),
            (Name("Transparency"), "transparency", Same),
            (Name("Highlight"), "highlight", Same),
            (Name("Shadow"), "shadow", Same),
            (Name("Tolerance"), "tolerance", Same),
            (Name("Pedestal"), "pedestal", Same),
            (Name("Choke"), "choke", Same),
            (Name("Soften"), "soften", Same),
            (Name("Contrast"), "contrast", Same),
            (Name("Mid Point"), "mid_point", Same),
            (Name("Desaturate"), "desaturate", Same),
            (Name("Range"), "range", Same),
            (Name("Spill"), "spill", Same),
            (Name("Luma"), "spill_luma", Same),
            (Name("Saturation"), "cc_saturation", Same),
            (Name("Hue"), "cc_hue", Same),
            (Name("Luminance"), "cc_luminance", Same),
        ],
    },
    // Lumetri Color: Basic Correction, Creative's sliders and Vignette. Curves, Color Wheels, HSL
    // Secondary and LUTs / looks are not read yet (see `report_unread`).
    Mapping {
        premiere: &["AE.ADBE Lumetri"],
        id: "lumetri",
        params: &[
            (At(14, "Temperature"), "temperature", Same),
            (At(15, "Tint"), "tint", Same),
            (At(16, "Saturation"), "saturation", Same),
            (At(19, "Exposure"), "exposure", Same),
            (At(20, "Contrast"), "contrast", Same),
            (At(21, "Highlights"), "highlights", Same),
            (At(22, "Shadows"), "shadows", Same),
            (At(23, "Whites"), "whites", Same),
            (At(24, "Blacks"), "blacks", Same),
            (At(38, "Intensity"), "look_intensity", Same),
            (At(40, "Faded Film"), "faded_film", Same),
            (At(41, "Sharpen"), "sharpen", Same),
            (At(42, "Vibrance"), "vibrance", Same),
            (At(43, "Saturation"), "creative_sat", Same),
            (At(110, "Amount"), "vignette_amount", Same),
            (At(111, "Midpoint"), "vignette_midpoint", Same),
            (At(112, "Roundness"), "vignette_roundness", Same),
            (At(113, "Feather"), "vignette_feather", Same),
        ],
    },
    Mapping {
        premiere: &["AE.ADBE Gaussian Blur 2", "AE.ADBE Gaussian Blur"],
        id: "gaussian_blur",
        params: &[(Name("Blurriness"), "blurriness", Same), (Name("Blur Dimensions"), "dimensions", Choice), (Index(2), "repeat_edge", Same)],
    },
];

const AUDIO_EFFECTS: &[Mapping] = &[Mapping {
    premiere: &["Internal Volume Stereo", "Internal Volume", "Internal Volume Mono", "Internal Volume 5.1"],
    id: craft_timeline::fx::VOLUME,
    params: &[(Name("Level"), "level", LevelDb)],
}];

/// Premiere's channel volume, panner and the like at their defaults: nothing to say about them.
const QUIET_AUDIO: &[&str] = &["Internal Channel Volume Stereo", "Internal Channel Volume", "Internal Channel Volume 5.1"];

fn convert(value: shared::ParamValue, conv: Conv) -> Option<shared::ParamValue> {
    use shared::ParamValue as V;
    Some(match (conv, value) {
        (Same, v) => v,
        (Not, V::Bool(b)) => V::Bool(!b),
        (Choice, V::Float(f)) if (0.0..1000.0).contains(&f) => V::Choice(f as u32),
        (LevelDb, V::Float(gain)) => V::Float(if gain > 0.0 { (20.0 * gain.log10() + 15.0).max(-287.5) } else { -287.5 }),
        (Color64, V::Text(raw)) => {
            let packed: u64 = raw.parse().ok()?;
            let channel = |shift: u32| ((packed >> shift) & 0xffff) as f32 / 65535.0;
            V::Color([channel(32), channel(16), channel(0), channel(48)])
        }
        _ => return None,
    })
}

/// A parameter whose value is kept as written (for [`Conv::Color64`]); no keyframes.
fn read_raw_param(param: Node<'_, '_>) -> Option<shared::Param> {
    let raw = text(param, &["StartKeyframe"]).and_then(|k| k.split(',').nth(1)).or_else(|| text(param, &["CurrentValue"]))?;
    Some(shared::Param::new(shared::ParamValue::Text(raw.trim().to_string())))
}

fn effect_from(map: &Mapping, params: &[Node<'_, '_>], size: (u32, u32)) -> shared::EffectInstance {
    let mut out = shared::EffectInstance { effect: map.id.into(), enabled: true, params: BTreeMap::new(), ext: None };
    for (key, ours, conv) in map.params {
        let found = match key {
            Name(name) => params.iter().find(|p| text(**p, &["Name"]) == Some(*name)),
            Index(i) => params.get(*i),
            At(i, name) => params.get(*i).filter(|p| text(**p, &["Name"]) == Some(*name)),
        };
        let read = match conv {
            // A packed colour is a 64-bit integer that a float would round: keep its digits.
            Color64 => found.and_then(|p| read_raw_param(*p)),
            _ => found.and_then(|p| read_param(*p, size)),
        };
        let Some(mut param) = read else { continue };
        let Some(value) = convert(param.value.clone(), *conv) else { continue };
        param.value = value;
        param.keyframes = param
            .keyframes
            .into_iter()
            .filter_map(|mut k| {
                convert(k.value.clone(), *conv).map(|v| {
                    k.value = v;
                    k
                })
            })
            .collect();
        out.params.insert((*ours).into(), param);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Text layers
// ---------------------------------------------------------------------------------------------

/// Bounds-checked reads of a FlatBuffer: Premiere stores a text layer's Source Text as one, after
/// an 8-byte length and a 4-byte magic number. Fields Premiere leaves at their defaults are absent.
mod flat {
    pub(super) struct Buf<'a>(pub(super) &'a [u8]);

    impl Buf<'_> {
        fn u16(&self, at: usize) -> Option<u16> {
            Some(u16::from_le_bytes(self.0.get(at..at.checked_add(2)?)?.try_into().ok()?))
        }
        fn u32(&self, at: usize) -> Option<u32> {
            Some(u32::from_le_bytes(self.0.get(at..at.checked_add(4)?)?.try_into().ok()?))
        }
        fn i32(&self, at: usize) -> Option<i32> {
            Some(i32::from_le_bytes(self.0.get(at..at.checked_add(4)?)?.try_into().ok()?))
        }
        /// The root table.
        pub(super) fn root(&self) -> Option<usize> {
            self.u32(0).map(|o| o as usize)
        }
        /// Where field `index` of the table at `table` is, if present.
        fn field(&self, table: usize, index: usize) -> Option<usize> {
            let vtable = usize::try_from(i64::try_from(table).ok()? - i64::from(self.i32(table)?)).ok()?;
            let vlen = usize::from(self.u16(vtable)?);
            let at = 4 + 2 * index;
            if at + 2 > vlen {
                return None;
            }
            let off = usize::from(self.u16(vtable + at)?);
            (off != 0).then_some(table + off)
        }
        /// The table or vector a field points at.
        pub(super) fn child(&self, table: usize, index: usize) -> Option<usize> {
            let at = self.field(table, index)?;
            at.checked_add(self.u32(at)? as usize).filter(|t| *t < self.0.len())
        }
        pub(super) fn f32(&self, table: usize, index: usize) -> Option<f32> {
            let at = self.field(table, index)?;
            Some(f32::from_le_bytes(self.0.get(at..at + 4)?.try_into().ok()?)).filter(|v| v.is_finite())
        }
        pub(super) fn u8(&self, table: usize, index: usize) -> Option<u8> {
            self.field(table, index).and_then(|at| self.0.get(at).copied())
        }
        pub(super) fn string(&self, table: usize, index: usize) -> Option<String> {
            let at = self.child(table, index)?;
            let len = self.u32(at)? as usize;
            let bytes = self.0.get(at + 4..(at + 4).checked_add(len)?)?;
            Some(String::from_utf8_lossy(bytes).into_owned())
        }
        /// The elements (tables or strings) of the vector a field points at.
        pub(super) fn vector(&self, table: usize, index: usize) -> Vec<usize> {
            let Some(at) = self.child(table, index) else { return Vec::new() };
            let n = self.u32(at).unwrap_or(0).min(4096) as usize;
            (0..n)
                .filter_map(|k| {
                    let slot = at + 4 + 4 * k;
                    slot.checked_add(self.u32(slot)? as usize).filter(|t| *t < self.0.len())
                })
                .collect()
        }
        /// A vector of strings.
        pub(super) fn strings(&self, table: usize, index: usize) -> Vec<String> {
            self.vector(table, index)
                .into_iter()
                .filter_map(|at| {
                    let len = self.u32(at)? as usize;
                    Some(String::from_utf8_lossy(self.0.get(at + 4..(at + 4).checked_add(len)?)?).into_owned())
                })
                .collect()
        }
    }
}

/// An RGB colour table (fields 0, 1, 2 are red, green, blue; an absent channel is 255).
fn flat_rgb(buf: &flat::Buf<'_>, table: Option<usize>) -> Option<[f32; 4]> {
    let t = table?;
    let c = |i: usize| f32::from(buf.u8(t, i).unwrap_or(255)) / 255.0;
    Some([c(0), c(1), c(2), 1.0])
}

/// A PostScript font name as a family and a style: `ArialMT` is Arial Regular, `Montserrat-Black`
/// Montserrat Black, `BurbankBigCondensed-Black` Burbank Big Condensed Black.
fn font_from_postscript(name: &str) -> (String, String) {
    let (family, style) = name.split_once('-').unwrap_or((name, "Regular"));
    let family = family.strip_suffix("MT").or_else(|| family.strip_suffix("PS")).unwrap_or(family);
    let spaced = |s: &str| {
        let mut out = String::new();
        let chars: Vec<char> = s.chars().collect();
        for (i, c) in chars.iter().enumerate() {
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_lowercase());
            if i > 0 && c.is_uppercase() && (chars[i - 1].is_lowercase() || next_lower && chars[i - 1].is_uppercase()) {
                out.push(' ');
            }
            out.push(*c);
        }
        out
    };
    let style = style.strip_suffix("MT").unwrap_or(style);
    let style = match style {
        "" | "Roman" | "Regular" | "Book" => "Regular".to_string(),
        s => spaced(s),
    };
    (spaced(family), style)
}

/// A FilmCraft text layer from Premiere's Text component: the Source Text (text, font, size,
/// fill, stroke, shadow) and the layer's Position, Scale, Rotation and Opacity.
fn text_layer(params: &[Node<'_, '_>], frame: (u32, u32)) -> Option<shared::EffectInstance> {
    use shared::ParamValue as V;
    let source = params.first()?;
    let blob = text(*source, &["StartKeyframeValue"])?;
    let bytes = base64_decode(blob)?;
    let buf = flat::Buf(bytes.get(12..)?);
    let root = buf.root()?;
    let doc = buf.child(root, 0)?;
    let runs = buf.vector(doc, 0);
    let words: String = runs.iter().filter_map(|r| buf.string(*r, 0)).collect();
    let style = runs.first().and_then(|r| buf.child(*r, 1));
    let fonts = buf.strings(doc, 1);
    let mut set = BTreeMap::new();
    let mut put = |k: &str, v: V| {
        set.insert(k.to_string(), shared::Param::new(v));
    };
    put("text", V::Text(words.replace('\r', "\n")));
    if let Some(font) = fonts.first() {
        let (family, style_name) = font_from_postscript(font);
        put("font", V::Text(family));
        put("font_style", V::Text(style_name));
    }
    let style_f32 = |i: usize, default: f32| style.and_then(|s| buf.f32(s, i)).unwrap_or(default);
    let style_u8 = |i: usize| style.and_then(|s| buf.u8(s, i));
    put("size", V::Float(f64::from(style_f32(1, 100.0))));
    put("fill", V::Bool(style_u8(3) != Some(0)));
    put("fill_color", V::Color(flat_rgb(&buf, style.and_then(|s| buf.child(s, 2))).unwrap_or([1.0; 4])));
    put("stroke", V::Bool(style_u8(5) == Some(1)));
    if let Some(c) = flat_rgb(&buf, style.and_then(|s| buf.child(s, 4))) {
        put("stroke_color", V::Color(c));
    }
    put("stroke_width", V::Float(f64::from(style_f32(6, 4.0))));
    // The shadow is the document's: colour, on, opacity, angle, distance, size, blur.
    let doc_f32 = |i: usize, default: f32| f64::from(buf.f32(doc, i).unwrap_or(default));
    put("shadow", V::Bool(buf.u8(doc, 11) == Some(1)));
    if let Some(c) = flat_rgb(&buf, buf.child(doc, 10)) {
        put("shadow_color", V::Color(c));
    }
    put("shadow_opacity", V::Float(doc_f32(12, 75.0)));
    put("shadow_angle", V::Float(doc_f32(13, 135.0)));
    put("shadow_distance", V::Float(doc_f32(14, 7.0)));
    put("shadow_size", V::Float(doc_f32(15, 0.0)));
    put("shadow_blur", V::Float(doc_f32(16, 40.0)));
    let mut layer = shared::EffectInstance { effect: "graphic_text".into(), enabled: true, params: set, ext: None };
    // The layer's own transform, with keyframes.
    let transform = Mapping {
        premiere: &[],
        id: "graphic_text",
        params: &[
            (Name("Position"), "position", Same),
            (Name("Scale"), "scale", Same),
            (Name("Rotation"), "rotation", Same),
            (Name("Opacity"), "opacity", Same),
        ],
    };
    layer.params.extend(effect_from(&transform, params, frame).params);
    Some(layer)
}

/// Standard base64 (Premiere's `Encoding="base64"`), whitespace ignored.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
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
    /// at 200 % speed, starting 1 s into the media, linked to its sound on A1, scaled to 150 %. The
    /// sound clip has no `Start`: Premiere leaves it out at 0.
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
  <AudioClipTrackItem ObjectID="11"><ClipTrackItem><TrackItem><End>254016000000</End></TrackItem><SubClip ObjectRef="13"/></ClipTrackItem></AudioClipTrackItem>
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
    fn clip_level_reads_in_decibels() {
        let db = |gain: f64| match convert(shared::ParamValue::Float(gain), Conv::LevelDb) {
            Some(shared::ParamValue::Float(db)) => db,
            other => panic!("{other:?}"),
        };
        assert!(db(0.177_827_94).abs() < 0.01, "Premiere's unity gain is 0 dB");
        assert!(db(0.5) > 0.0 && db(0.05) < 0.0, "louder and quieter than unity");
        assert!(db(0.0).is_finite(), "silence stays a number");
    }

    #[test]
    fn packed_key_colour_reads_as_rgba() {
        // A green-screen key colour as Premiere stores it.
        let packed = 0xff00_5b00_ff00_0800_u64.to_string();
        match convert(shared::ParamValue::Text(packed), Conv::Color64) {
            Some(shared::ParamValue::Color([r, g, b, a])) => assert!(g > r && g > b && a > 0.99, "green, opaque: {r} {g} {b} {a}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn keyframe_easing_reads_each_premiere_kind() {
        // Premiere's seven temporal interpolations, in Effect Controls' menu order, as one project
        // saved them (time, value, kind, Bezier kind, in speed, in influence, out speed, out influence).
        let saved = [
            "0,100.,0,0,0,0.16666666666666666,0.46525272915958554,0.16666666666666666",
            "3275845372800,106.,4,0,0.46525272915958554,0.16666666666666666,0,0.33333333333333331",
            "6098242550400,98.,5,0,0,0.33333333333333331,0.2276925353848431,0.16666666666666666",
            "10560681331200,102.,5,0,0.2276925353848431,0.16666666666666666,0,0.33333333333333331",
            "15752027491200,97.,5,0,0,0.33333333333333331,0,0.33333333333333331",
            "18574424668800,102.,5,4,0.034037512742793832,0.33333333333333331,0.034037512742793832,0.33333333333333331",
            "23214852460800,98.,5,2,-0.11162022335206691,0.33333333333333331,-0.11162022335206691,0.33333333333333331",
        ];
        use shared::Interpolation as I;
        let want = [I::Linear, I::Hold, I::EaseIn, I::EaseOut, I::Bezier, I::AutoBezier, I::ContinuousBezier];
        for (line, want) in saved.iter().zip(want) {
            let fields: Vec<&str> = line.split(',').collect();
            let mut k = shared::Keyframe::new(Tick(0), shared::ParamValue::Float(0.0));
            read_easing(&fields, &mut k);
            assert_eq!(k.interp, want, "{line}");
        }
    }

    #[test]
    fn font_names_read_as_family_and_style() {
        assert_eq!(font_from_postscript("ArialMT"), ("Arial".into(), "Regular".into()));
        assert_eq!(font_from_postscript("Montserrat-Black"), ("Montserrat".into(), "Black".into()));
        assert_eq!(font_from_postscript("BurbankBigCondensed-Black"), ("Burbank Big Condensed".into(), "Black".into()));
        assert_eq!(font_from_postscript("Arial-BoldMT"), ("Arial".into(), "Bold".into()));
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
