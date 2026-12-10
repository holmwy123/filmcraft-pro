//! AI masks (FilmCraft Pro): click an object in the Program monitor and get a mask that follows
//! its outline, then track it through the clip. SAM 2.1 (`filmcraft-segment`) does the work on the
//! GPU; its result is traced into the mask's path (several outlines for pieces and holes), one
//! hold keyframe per frame, so feather, expansion, opacity, invert, modes and every effect that
//! takes a mask work as with a drawn one.
//!
//! The model loads on first use and is freed after `ai.unloadSeconds` without use
//! ([`tick`]), so it holds no video memory while you edit. Builds without the `ai-masks` feature
//! keep the commands and say they are not available.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{Result, Session};

/// Settings ▸ AI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AiPrefs {
    /// The SAM 2.1 checkpoint AI masks use (`sam2.1-large`, `sam2.1-base-plus`, …).
    pub mask_model: String,
    /// Run on the graphics card when it can (else on the CPU, much slower).
    pub use_gpu: bool,
    /// Free the model from (video) memory after this long without use.
    pub unload_seconds: u32,
}

impl Default for AiPrefs {
    fn default() -> Self {
        Self { mask_model: "sam2.1-large".into(), use_gpu: true, unload_seconds: 120 }
    }
}

type Run = fn(&mut Session, &Value) -> Result<Value>;

fn spec(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: |_| Ok(()), run, journal: false, named: crate::commands::NamedKeys::NONE }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        spec("ai.models", "AI Mask Models", "{}", imp::models),
        spec("ai.downloadModel", "Download AI Mask Model", r#"{"model":str?,"wait":bool?}"#, imp::download),
        spec("ai.deleteModel", "Delete AI Mask Model", r#"{"model":str}"#, imp::delete),
        spec("ai.unload", "Free AI Model Memory", "{}", |_, _| {
            imp::unload();
            Ok(json!({"loaded": false}))
        }),
        spec(
            "masks.aiSelect",
            "Select Object (AI Mask)",
            r#"{"clip":id?,"effect":int|str?,"mask":int?,"x":f64,"y":f64 (clip pixels),"add":bool (false: take away)?,"new":bool (start a new AI mask)?,"time":ticks?}"#,
            imp::select,
        ),
        spec("masks.aiPreview", "Preview Object (AI Mask)", r#"{"clip":id?,"x":f64,"y":f64 (clip pixels),"time":ticks?}"#, imp::preview),
        spec(
            "masks.aiTrack",
            "Track AI Mask",
            r#"{"clip":id?,"effect":int|str?,"mask":int?,"direction":"forward|backward"?,"frames":n?,"wait":bool?}"#,
            imp::track,
        ),
    ]
}

/// Free the model once it has gone unused for the set time. The app calls this every frame.
pub fn tick(s: &Session) {
    imp::idle_unload(std::time::Duration::from_secs(u64::from(s.prefs.ai.unload_seconds.max(5))));
}

/// Whether a model is in memory (for the status bar).
pub fn loaded() -> Option<String> {
    imp::loaded()
}

#[cfg(not(feature = "ai-masks"))]
mod imp {
    use super::{Result, Session, Value, json};

    const OFF: &str = "AI masks are not in this build (built without the `ai-masks` feature)";

    pub fn models(_: &mut Session, _: &Value) -> Result<Value> {
        Ok(json!({"available": false, "reason": OFF, "models": []}))
    }
    pub fn download(_: &mut Session, _: &Value) -> Result<Value> {
        Err(crate::EngineError::Other(OFF.into()))
    }
    pub fn delete(_: &mut Session, _: &Value) -> Result<Value> {
        Err(crate::EngineError::Other(OFF.into()))
    }
    pub fn select(_: &mut Session, _: &Value) -> Result<Value> {
        Err(crate::EngineError::Other(OFF.into()))
    }
    pub fn track(_: &mut Session, _: &Value) -> Result<Value> {
        Err(crate::EngineError::Other(OFF.into()))
    }
    pub fn preview(_: &mut Session, _: &Value) -> Result<Value> {
        Err(crate::EngineError::Other(OFF.into()))
    }
    pub fn unload() {}
    pub fn idle_unload(_: std::time::Duration) {}
    pub fn loaded() -> Option<String> {
        None
    }
}

#[cfg(feature = "ai-masks")]
mod imp {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::time::Duration;

    use web_time::Instant;

    use filmcraft_geom::Vec2;
    use filmcraft_project::{AiClick, AiMask, ClipId, Mask, MaskPath, ParamValue};
    use filmcraft_segment::models::{self, ModelInfo};
    use filmcraft_segment::{Embedding, Point, Sam2, Tracker, Weights};
    use filmcraft_time::Tick;

    use super::{Result, Session, Value, json};
    use crate::EngineError;
    use crate::commands::{bad, bool_p, f64_p, str_p, time_p, u64_p};
    use crate::masks::{MaskSel, PendingTrack, effect_index, target_clip};

    /// One AI mask's tracker, by clip, effect and mask.
    type Key = (u64, usize, usize);

    struct Host {
        sam: Arc<Sam2>,
        model: String,
        device: &'static str,
        last_used: Instant,
        trackers: HashMap<Key, Tracker>,
        /// A tracking job is using the model.
        busy: bool,
        /// The frame last encoded (for hovering and clicking on it), by media item and time.
        frame: Option<(FrameKey, Arc<(Embedding, Frame)>)>,
        /// The frame being encoded in the background.
        encoding: Option<FrameKey>,
    }

    type FrameKey = (u64, i64);

    static HOST: Mutex<Option<Host>> = Mutex::new(None);
    /// The model is being loaded in the background (hovering doesn't wait for it).
    static LOADING: Mutex<bool> = Mutex::new(false);

    fn host() -> MutexGuard<'static, Option<Host>> {
        HOST.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn unload() {
        *host() = None;
    }

    pub fn idle_unload(after: Duration) {
        let mut h = host();
        if h.as_ref().is_some_and(|x| !x.busy && x.last_used.elapsed() >= after) {
            *h = None;
        }
    }

    pub fn loaded() -> Option<String> {
        host().as_ref().map(|h| format!("{} on the {}", h.model, h.device))
    }

    fn models_dir() -> Result<std::path::PathBuf> {
        crate::transcript::models_dir().ok_or_else(|| EngineError::Other("no data folder for AI models".into()))
    }

    fn model_of(s: &Session, p: &Value) -> Result<&'static ModelInfo> {
        let id = str_p(p, "model").unwrap_or(&s.prefs.ai.mask_model).to_string();
        models::find(&id).ok_or_else(|| bad("ai", format!("unknown model `{id}`")))
    }

    pub fn models(s: &mut Session, _: &Value) -> Result<Value> {
        let dir = models_dir().ok();
        Ok(json!({
            "available": true,
            "selected": s.prefs.ai.mask_model,
            "loaded": loaded(),
            "models": models::MODELS.iter().map(|m| json!({
                "id": m.id, "name": m.name, "approxMb": m.approx_mb, "source": m.url, "license": "Apache-2.0",
                "installed": dir.as_ref().is_some_and(|d| models::installed(d, m)),
            })).collect::<Vec<_>>(),
        }))
    }

    /// Remove a downloaded checkpoint (it is downloaded again on the next use). The model in
    /// memory is freed first, so the file is not held open.
    pub fn delete(s: &mut Session, p: &Value) -> Result<Value> {
        let m = model_of(s, p)?;
        let dir = models_dir()?;
        let file = models::path(&dir, m);
        if !file.is_file() {
            return Ok(json!({"model": m.id, "deleted": false}));
        }
        unload();
        std::fs::remove_file(&file).map_err(|e| EngineError::Other(format!("could not delete {}: {e}", file.display())))?;
        Ok(json!({"model": m.id, "deleted": true}))
    }

    pub fn download(s: &mut Session, p: &Value) -> Result<Value> {
        let m = model_of(s, p)?;
        let dir = models_dir()?;
        if models::installed(&dir, m) {
            return Ok(json!({"model": m.id, "installed": true}));
        }
        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let job = crate::Job { id, label: format!("Download {}", m.name), progress: Default::default(), result: Default::default() };
        let (prog, res) = (job.progress.clone(), job.result.clone());
        let run = move || {
            use std::sync::atomic::Ordering;
            let t0 = Instant::now();
            let r = models::download(&dir, m, &mut |done, total| {
                prog.total.store(total.max(1) / 1_000_000, Ordering::Relaxed);
                prog.done.store(done / 1_000_000, Ordering::Relaxed);
                *prog.status.lock().unwrap_or_else(|e| e.into_inner()) = format!("{} of {} MB", done / 1_000_000, total / 1_000_000);
                !prog.cancel.load(Ordering::Relaxed)
            });
            *prog.status.lock().unwrap_or_else(|e| e.into_inner()) = match &r {
                Ok(_) => format!("Downloaded {}", m.name),
                Err(e) => e.to_string(),
            };
            prog.finished.store(true, Ordering::Relaxed);
            *res.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(r.map(|_| filmcraft_export::Report { seconds: t0.elapsed().as_secs_f64(), ..Default::default() }).map_err(|e| e.to_string()));
        };
        let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
        s.jobs.push(job);
        if bool_p(p, "wait").unwrap_or(false) {
            run();
        } else {
            std::thread::Builder::new().name("filmcraft-ai-download".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
        }
        Ok(json!({"job": id, "model": m.id, "approxMb": m.approx_mb}))
    }

    /// The model, loading it if needed (on the GPU when the settings and the machine allow).
    fn ensure_loaded(s: &Session) -> Result<()> {
        if host().as_ref().is_some_and(|h| h.model == s.prefs.ai.mask_model) {
            return Ok(());
        }
        let m = models::find(&s.prefs.ai.mask_model).unwrap_or(&models::MODELS[3]);
        let dir = models_dir()?;
        if !models::installed(&dir, m) {
            return Err(EngineError::Other(format!("{} isn't downloaded yet (about {} MB): run ai.downloadModel first", m.name, m.approx_mb)));
        }
        let ws = Weights::from_pytorch_file(&models::path(&dir, m)).map_err(|e| EngineError::Other(e.to_string()))?;
        let (device, label) = filmcraft_segment::pick_device(s.prefs.ai.use_gpu).ok_or_else(|| EngineError::Other("no device to run AI masks on".into()))?;
        let sam = Sam2::load(&ws, (m.config)(), &device).map_err(|e| EngineError::Other(e.to_string()))?;
        *host() = Some(Host {
            sam: Arc::new(sam),
            model: m.id.into(),
            device: label,
            last_used: Instant::now(),
            trackers: HashMap::new(),
            busy: false,
            frame: None,
            encoding: None,
        });
        Ok(())
    }

    /// A decoded frame, RGB8.
    #[derive(Clone)]
    struct Frame {
        rgb: Vec<u8>,
        w: usize,
        h: usize,
    }

    /// A frame of the clip's media at media time `t`: encoded, and its pixels (the edges are
    /// refined against them).
    fn embed(sam: &Sam2, src: &filmcraft_media::SharedSource, t: Tick, size: (u32, u32)) -> Option<(Embedding, Frame)> {
        let side = sam.config.image_size as f32;
        let scale = (side / size.0.max(1) as f32).max(side / size.1.max(1) as f32).min(1.0);
        let f = src.video_frame(filmcraft_media::FrameRequest { time: t, scale }).ok()?;
        let rgba = f.to_rgba8();
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        let (w, h) = (f.width as usize, f.height as usize);
        let x = sam.preprocess(&rgb, w, h).ok()?;
        Some((sam.encode_tensor(x), Frame { rgb, w, h }))
    }

    /// The mask's edge field: logits at twice their resolution, refined against the frame, leaning
    /// on the previous frame's where unsure. Returns the field and its probability (the next
    /// frame's `prev`).
    fn edge_field(masks: burn::tensor::Tensor<4>, frame: &Frame, prev: Option<&[f32]>) -> ((Vec<f32>, usize), Vec<f32>) {
        let (logits, side) = filmcraft_segment::logit_field(masks, 2);
        let guide = filmcraft_segment::refine::luma_grid(&frame.rgb, frame.w, frame.h, side);
        let (field, prob) = filmcraft_segment::refine::refine(&logits, &guide, side, prev);
        ((field, side), prob)
    }

    /// Mask logits (model space, quarter resolution) → a mask path in clip pixels: the largest
    /// piece as the path, the other pieces and the holes as extra outlines. The field is traced at
    /// twice the logits' resolution for smoother edges.
    fn path_of(field: (Vec<f32>, usize), size: (u32, u32)) -> MaskPath {
        let (field, g) = field;
        let outlines = filmcraft_segment::contour::outlines(&field, g, g, (g * g) as f32 * 2.0e-4, 0.35);
        let (sx, sy) = (f64::from(size.0) / g as f64, f64::from(size.1) / g as f64);
        let to_clip = |o: &Vec<[f32; 2]>| -> Vec<Vec2> { o.iter().map(|p| Vec2::new((f64::from(p[0]) + 0.5) * sx, (f64::from(p[1]) + 0.5) * sy)).collect() };
        let mut it = outlines.iter();
        match it.next() {
            Some(main) => {
                let mut p = MaskPath::polygon(&to_clip(main));
                p.extra = it.map(to_clip).collect();
                p
            }
            None => MaskPath { vertices: Vec::new(), closed: true, extra: Vec::new() },
        }
    }

    /// The target mask (`clip`, `effect`, `mask`, or the selection), its clip, and the frame it is on.
    struct Target {
        clip: ClipId,
        effect: usize,
        mask: Option<usize>,
        item: filmcraft_project::TrackItem,
    }

    fn target(s: &Session, p: &Value, cmd: &str) -> Result<Target> {
        let clip = target_clip(s, p)?;
        let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
        let (_, it) = seq.find_item(clip).ok_or_else(|| bad(cmd, "no such clip"))?;
        let sel = s.state.selected_mask;
        // an AI mask goes on Opacity unless an effect is named or a mask of another one is selected
        let effect = match p.get("effect") {
            Some(_) => effect_index(&it.effects, p.get("effect"), sel, clip).ok_or_else(|| bad(cmd, "no such effect on the clip"))?,
            None => sel
                .filter(|x| x.clip == clip)
                .map(|x| x.effect)
                .or_else(|| it.effects.iter().position(|e| e.effect == "opacity"))
                .ok_or_else(|| bad(cmd, "the clip has no Opacity"))?,
        };
        let mask = u64_p(p, "mask").map(|m| m as usize).or(sel.filter(|x| x.clip == clip && x.effect == effect).map(|x| x.mask));
        Ok(Target { clip, effect, mask, item: it.clone() })
    }

    pub fn select(s: &mut Session, p: &Value) -> Result<Value> {
        const CMD: &str = "masks.aiSelect";
        let (x, y) = (f64_p(p, "x").ok_or_else(|| bad(CMD, "need `x`"))?, f64_p(p, "y").ok_or_else(|| bad(CMD, "need `y`"))?);
        let add = bool_p(p, "add").unwrap_or(true);
        let mut t = target(s, p, CMD)?;
        let fresh = bool_p(p, "new").unwrap_or(false)
            || t.mask.is_none_or(|m| t.item.effects.get(t.effect).and_then(|e| e.masks.get(m)).is_none_or(|m| m.ai.is_none()));
        let it = t.item.clone();
        let ph = time_p(s, p, "").unwrap_or(s.playhead());
        if !it.range().contains(ph) {
            return Err(bad(CMD, "the playhead isn't on the clip"));
        }
        let mt = it.source_time_at(ph);
        let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media".into()))?;
        let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
        let rate = s.project.item(it.item).map(|i| i.frame_rate()).unwrap_or_else(|| s.sequence_rate());
        let fd = rate.frame_duration().0.max(1);
        ensure_loaded(s)?;
        let mut guard = host();
        let h = guard.as_mut().ok_or_else(|| EngineError::Other("the AI model isn't loaded".into()))?;
        if h.busy {
            return Err(bad(CMD, "an AI mask is being tracked; wait for it or stop it"));
        }
        h.last_used = Instant::now();
        let sam = h.sam.clone();
        let fkey: FrameKey = (it.item.0, mt.0);
        let (emb, picture) = match h.frame.as_ref().filter(|(k, _)| *k == fkey) {
            Some((_, f)) => (f.0.clone(), f.1.clone()),
            None => {
                let e = embed(&sam, &src, mt, size).ok_or_else(|| EngineError::Other("can't decode the frame".into()))?;
                h.frame = Some((fkey, Arc::new(e.clone())));
                e
            }
        };
        // a new mask: add it first, so its index is known
        if fresh {
            let (clip, effect) = (t.clip, t.effect);
            let model = h.model.clone();
            drop(guard);
            let idx = s.edit("Add AI Mask", |pr, st| {
                let seq = st.active_sequence.ok_or(EngineError::NoSequence)?;
                let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
                let (_, it) = q.find_item_mut(clip).ok_or_else(|| bad(CMD, "no such clip"))?;
                let e = it.effects.get_mut(effect).ok_or_else(|| bad(CMD, "no such effect"))?;
                let n = e.masks.iter().filter(|m| m.ai.is_some()).count() + 1;
                let mut m = Mask::new(format!("AI Mask {n}"), MaskPath::default());
                m.feather.value = ParamValue::Float(2.0);
                m.ai = Some(AiMask { model, clicks: Default::default() });
                e.masks.push(m);
                st.selected_mask = Some(MaskSel { clip, effect, mask: e.masks.len() - 1 });
                Ok(e.masks.len() - 1)
            })?;
            t.mask = Some(idx);
            guard = host();
        }
        let h = guard.as_mut().ok_or_else(|| EngineError::Other("the AI model was freed".into()))?;
        let mi = t.mask.ok_or_else(|| bad(CMD, "no mask"))?;
        let key: Key = (t.clip.0, t.effect, mi);
        let frame = (mt.0.max(0) / fd) as usize;
        let num_frames = ((it.source_time_at(it.end() - Tick(1)).0.max(it.source_time_at(it.start).0)) / fd) as usize + 1;
        let tracker = h.trackers.entry(key).or_insert_with(|| Tracker::new(num_frames));
        let side = sam.config.image_size as f64;
        let pt = Point { x: (x / f64::from(size.0.max(1)) * side) as f32, y: (y / f64::from(size.1.max(1)) * side) as f32, add };
        let r = tracker.click(&sam, frame, &emb, &[pt], false);
        let path = path_of(edge_field(r.masks, &picture, None).0, size);
        let pieces = 1 + path.extra.len();
        let found = !path.vertices.is_empty();
        drop(guard);
        let (clip, effect) = (t.clip, t.effect);
        s.edit("AI Mask", move |pr, st| {
            let seq = st.active_sequence.ok_or(EngineError::NoSequence)?;
            let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
            let (_, it) = q.find_item_mut(clip).ok_or_else(|| bad(CMD, "no such clip"))?;
            let m = it.effects.get_mut(effect).and_then(|e| e.masks.get_mut(mi)).ok_or_else(|| bad(CMD, "the mask is gone"))?;
            if let Some(ai) = &mut m.ai {
                ai.clicks.entry(mt.0).or_default().push(AiClick { x, y, add });
            }
            if m.path.keyframes.is_empty() {
                m.path.value = ParamValue::Path(path.clone());
            }
            m.path.put_keyframe(mt, ParamValue::Path(path));
            if let Ok(i) = m.path.keyframes.binary_search_by_key(&mt, |k| k.time) {
                m.path.keyframes[i].interp = filmcraft_project::Interpolation::Hold;
            }
            st.selected_mask = Some(MaskSel { clip, effect, mask: mi });
            Ok(())
        })?;
        Ok(json!({"mask": mi, "effect": effect, "found": found, "pieces": if found { pieces } else { 0 }, "objectScore": r.obj_score}))
    }

    /// What would be selected at a point: the outlines (clip pixels) of the object under it, for
    /// highlighting while hovering. Loading the model and encoding the frame happen in the
    /// background; until then the answer is `{"pending": …}` and the caller asks again.
    pub fn preview(s: &mut Session, p: &Value) -> Result<Value> {
        const CMD: &str = "masks.aiPreview";
        let (x, y) = (f64_p(p, "x").ok_or_else(|| bad(CMD, "need `x`"))?, f64_p(p, "y").ok_or_else(|| bad(CMD, "need `y`"))?);
        let clip = target_clip(s, p)?;
        let it = s.active_sequence().and_then(|q| q.find_item(clip)).map(|(_, i)| i.clone()).ok_or_else(|| bad(CMD, "no such clip"))?;
        let ph = time_p(s, p, "").unwrap_or(s.playhead());
        if !it.range().contains(ph) {
            return Ok(json!({"outlines": []}));
        }
        let mt = it.source_time_at(ph);
        let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media".into()))?;
        let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
        // the model: loaded in the background the first time
        let loaded_now = host().as_ref().is_some_and(|h| h.model == s.prefs.ai.mask_model);
        if !loaded_now {
            let mut loading = LOADING.lock().unwrap_or_else(|e| e.into_inner());
            if !*loading {
                let m = models::find(&s.prefs.ai.mask_model).unwrap_or(&models::MODELS[3]);
                let dir = models_dir()?;
                if !models::installed(&dir, m) {
                    return Err(EngineError::Other(format!("{} isn't downloaded yet", m.name)));
                }
                *loading = true;
                let gpu = s.prefs.ai.use_gpu;
                std::thread::Builder::new()
                    .name("filmcraft-ai-load".into())
                    .spawn(move || {
                        let loaded = Weights::from_pytorch_file(&models::path(&dir, m)).ok().and_then(|ws| {
                            filmcraft_segment::pick_device(gpu).and_then(|(d, label)| Sam2::load(&ws, (m.config)(), &d).ok().map(|sam| (sam, label)))
                        });
                        if let Some((sam, label)) = loaded {
                            *host() = Some(Host {
                                sam: Arc::new(sam),
                                model: m.id.into(),
                                device: label,
                                last_used: Instant::now(),
                                trackers: HashMap::new(),
                                busy: false,
                                frame: None,
                                encoding: None,
                            });
                        }
                        *LOADING.lock().unwrap_or_else(|e| e.into_inner()) = false;
                    })
                    .map_err(|e| EngineError::Other(e.to_string()))?;
            }
            return Ok(json!({"pending": "loading"}));
        }
        let key: FrameKey = (it.item.0, mt.0);
        let mut g = host();
        let Some(h) = g.as_mut() else { return Ok(json!({"pending": "loading"})) };
        if h.busy {
            return Ok(json!({"outlines": [], "busy": true}));
        }
        h.last_used = Instant::now();
        let cached = h.frame.as_ref().filter(|(k, _)| *k == key).map(|(_, f)| f.clone());
        let Some(frame) = cached else {
            if h.encoding != Some(key) {
                h.encoding = Some(key);
                let sam = h.sam.clone();
                std::thread::Builder::new()
                    .name("filmcraft-ai-encode".into())
                    .spawn(move || {
                        let e = embed(&sam, &src, mt, size);
                        if let Some(h) = host().as_mut() {
                            if let Some(e) = e {
                                h.frame = Some((key, Arc::new(e)));
                            }
                            if h.encoding == Some(key) {
                                h.encoding = None;
                            }
                        }
                    })
                    .map_err(|e| EngineError::Other(e.to_string()))?;
            }
            return Ok(json!({"pending": "encoding"}));
        };
        let sam = h.sam.clone();
        drop(g);
        let side = sam.config.image_size as f64;
        let pt = Point { x: (x / f64::from(size.0.max(1)) * side) as f32, y: (y / f64::from(size.1.max(1)) * side) as f32, add: true };
        let pred = sam.predict(&frame.0, &[pt], None, true);
        let found = pred.score() > 0.0;
        let path = path_of(filmcraft_segment::logit_field(pred.best_mask(), 1), size);
        let outline = |o: &[Vec2]| o.iter().map(|v| json!([v.x, v.y])).collect::<Vec<_>>();
        let mut outlines = Vec::new();
        if found && !path.vertices.is_empty() {
            outlines.push(outline(&path.vertices.iter().map(|v| v.p).collect::<Vec<_>>()));
            outlines.extend(path.extra.iter().map(|o| outline(o)));
        }
        Ok(json!({"outlines": outlines}))
    }

    pub fn track(s: &mut Session, p: &Value) -> Result<Value> {
        const CMD: &str = "masks.aiTrack";
        let t = target(s, p, CMD)?;
        let mi = t.mask.ok_or_else(|| bad(CMD, "select an AI mask (or pass `mask`)"))?;
        let it = t.item.clone();
        if it.effects.get(t.effect).and_then(|e| e.masks.get(mi)).is_none_or(|m| m.ai.is_none()) {
            return Err(bad(CMD, "that mask isn't an AI mask: use masks.track"));
        }
        if s.mask_jobs.iter().any(|j| j.target.clip == t.clip && j.target.effect == t.effect && j.target.mask == mi) {
            return Err(bad(CMD, "this mask is already being tracked"));
        }
        let backward = match str_p(p, "direction").unwrap_or("forward") {
            "forward" => false,
            "backward" => true,
            d => return Err(bad(CMD, format!("direction `{d}`: forward or backward"))),
        };
        let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
        let rate = s.project.item(it.item).map(|i| i.frame_rate()).unwrap_or_else(|| s.sequence_rate());
        let fd = rate.frame_duration().0.max(1);
        let ph = time_p(s, p, "").unwrap_or(s.playhead()).clamp(it.start, it.end() - Tick(1));
        let mt0 = it.source_time_at(ph);
        let (a, b) = (it.source_time_at(it.start), it.source_time_at(it.end() - Tick(1)));
        let (lo, hi) = (a.min(b).0 / fd, a.max(b).0 / fd);
        let f0 = mt0.0 / fd;
        let room = if backward { f0 - lo } else { hi - f0 };
        let steps = u64_p(p, "frames").map_or(room, |n| (n as i64).min(room)).max(0) as usize;
        if steps == 0 {
            return Err(bad(CMD, if backward { "already at the clip's first frame" } else { "already at the clip's last frame" }));
        }
        let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media".into()))?;
        let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
        ensure_loaded(s)?;
        let key: Key = (t.clip.0, t.effect, mi);
        {
            let mut g = host();
            let h = g.as_mut().ok_or_else(|| EngineError::Other("the AI model isn't loaded".into()))?;
            if h.busy {
                return Err(bad(CMD, "another AI mask is being tracked"));
            }
            if !h.trackers.contains_key(&key) {
                return Err(bad(CMD, "click the object on a frame first (the mask's clicks are gone from memory: click again)"));
            }
            h.busy = true;
        }
        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let job = crate::Job {
            id,
            label: format!("Track AI mask ({})", if backward { "backward" } else { "forward" }),
            progress: Default::default(),
            result: Default::default(),
        };
        job.progress.total.store(steps as u64 + 1, std::sync::atomic::Ordering::Relaxed);
        let keys: Arc<Mutex<Vec<(Tick, MaskPath)>>> = Arc::default();
        let (prog, res, out) = (job.progress.clone(), job.result.clone(), keys.clone());
        let run = move || {
            use std::sync::atomic::Ordering;
            let t0 = Instant::now();
            let mut done = 0u64;
            let mut err: Option<String> = None;
            let mut prev: Option<Vec<f32>> = None;
            for step in 0..=steps {
                if prog.cancel.load(Ordering::Relaxed) {
                    err = Some("stopped".into());
                    break;
                }
                let f = if backward { f0 - step as i64 } else { f0 + step as i64 };
                let mt = Tick(f * fd);
                let mut g = host();
                let Some(h) = g.as_mut() else {
                    err = Some("the AI model was freed".into());
                    break;
                };
                h.last_used = Instant::now();
                let sam = h.sam.clone();
                let Some(tracker) = h.trackers.get_mut(&key) else {
                    err = Some("the mask's clicks are gone from memory".into());
                    break;
                };
                let Some((emb, picture)) = embed(&sam, &src, mt, size) else {
                    err = Some(format!("can't decode frame {f}"));
                    break;
                };
                let mut frames = |i: usize| if i as i64 == f { Some(emb.clone()) } else { embed(&sam, &src, Tick(i as i64 * fd), size).map(|e| e.0) };
                let Some(r) = tracker.track(&sam, f.max(0) as usize, &mut frames, backward) else {
                    err = Some(format!("can't decode frame {f}"));
                    break;
                };
                drop(g);
                let (field, prob) = edge_field(r.masks, &picture, prev.as_deref());
                prev = Some(prob);
                let path = path_of(field, size);
                lock(&out).push((mt, path));
                done += 1;
                prog.done.store(done, Ordering::Relaxed);
                *lock(&prog.status) = format!("Frame {} of {}", step + 1, steps + 1);
            }
            if let Some(h) = host().as_mut() {
                h.busy = false;
                h.last_used = Instant::now();
            }
            let secs = t0.elapsed().as_secs_f64();
            *lock(&prog.status) = match &err {
                Some(e) => format!("{e} ({done} frame(s) tracked)"),
                None => format!("Tracked {done} frame(s) in {secs:.1}s"),
            };
            prog.finished.store(true, Ordering::Relaxed);
            *lock(&res) = Some(match err {
                // the frames tracked so far are already in the mask; the job says it was cancelled
                Some(e) if e == "stopped" => Err(format!("Cancelled: {done} frame(s) tracked are kept")),
                Some(e) => Err(e),
                None => Ok(filmcraft_export::Report { frames: done, seconds: secs, render_fps: done as f64 / secs.max(1e-6), ..Default::default() }),
            });
        };
        let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
        s.jobs.push(job);
        s.mask_jobs.push(PendingTrack::new(id, MaskSel { clip: t.clip, effect: t.effect, mask: mi }, seq_id, keys, s.document_epoch, true));
        if bool_p(p, "wait").unwrap_or(false) {
            run();
            crate::masks::poll(s);
        } else {
            std::thread::Builder::new().name("filmcraft-ai-track".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
        }
        Ok(json!({"job": id, "frames": steps + 1}))
    }

    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Tests: put a model in memory under `id` (the small random-weight fixture model).
    #[cfg(test)]
    pub(crate) fn install(sam: Sam2, id: &str) {
        *host() = Some(Host {
            sam: Arc::new(sam),
            model: id.into(),
            device: "CPU",
            last_used: Instant::now(),
            trackers: HashMap::new(),
            busy: false,
            frame: None,
            encoding: None,
        });
    }
}

#[cfg(all(test, feature = "ai-masks"))]
mod tests {
    use super::{Session, imp, json, loaded};

    /// The small random-weight SAM 2.1 of filmcraft-segment's fixtures, on the CPU: the commands'
    /// plumbing (a mask made from a click, its keyframes, tracking) without a download.
    fn small_model() -> filmcraft_segment::Sam2 {
        let p = format!("{}/../segment/tests/fixtures/sam2_small_random.safetensors", env!("CARGO_MANIFEST_DIR"));
        let ws = filmcraft_segment::Weights::from_safetensors(&std::fs::read(p).unwrap()).unwrap();
        let mut cfg = filmcraft_segment::Config::tiny();
        cfg.trunk.embed_dim = 16;
        cfg.trunk.stages = vec![1, 2, 2, 1];
        cfg.trunk.global_att_blocks = vec![4];
        cfg.image_size = 256;
        let (d, _) = filmcraft_segment::pick_device(false).unwrap();
        filmcraft_segment::Sam2::load(&ws, cfg, &d).unwrap()
    }

    #[test]
    fn a_click_makes_an_ai_mask_and_tracking_keys_every_frame() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let it = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
        s.set_playhead(it.start + filmcraft_time::Tick(it.duration.0 / 2));
        s.state.selection = vec![it.id];
        s.prefs.ai.mask_model = "test-small".into();
        imp::install(small_model(), "test-small");
        // hovering: the frame is encoded in the background, then the outline under the point comes back
        let mut answer = json!({});
        for _ in 0..200 {
            answer = s.execute("masks.aiPreview", json!({"x": 900.0, "y": 500.0})).unwrap();
            if answer.get("pending").is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(answer["outlines"].is_array(), "{answer}");
        let r = s.execute("masks.aiSelect", json!({"x": 900.0, "y": 500.0})).unwrap();
        let mi = r["mask"].as_u64().unwrap() as usize;
        let mask =
            |s: &Session| s.active_sequence().unwrap().video_tracks[0].items[0].effects.iter().find(|e| e.effect == "opacity").unwrap().masks[mi].clone();
        let m = mask(&s);
        assert!(m.ai.as_ref().is_some_and(|a| a.clicks.values().flatten().count() == 1), "the click is kept");
        assert_eq!(m.path.keyframes.len(), 1, "a keyframe at the clicked frame");
        // a second click refines the same mask
        let r2 = s.execute("masks.aiSelect", json!({"x": 400.0, "y": 300.0, "add": false})).unwrap();
        assert_eq!(r2["mask"], r["mask"]);
        assert!(mask(&s).ai.unwrap().clicks.values().flatten().count() == 2);
        let r = s.execute("masks.aiTrack", json!({"direction": "forward", "frames": 3, "wait": true})).unwrap();
        assert_eq!(r["frames"], 4, "{r}");
        let m = mask(&s);
        assert!(m.path.keyframes.len() >= 4, "{}", m.path.keyframes.len());
        assert!(m.path.keyframes.iter().all(|k| k.interp == filmcraft_project::Interpolation::Hold), "each frame keeps its own outline");
        assert!(s.execute("masks.aiTrack", json!({"direction": "sideways"})).is_err());
        imp::unload();
        assert!(loaded().is_none());
    }
}
