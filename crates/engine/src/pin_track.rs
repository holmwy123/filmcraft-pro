//! Pin tracking: `tracking.pin` keeps a clip (a picture, a title, a logo) stuck to a spot of the
//! footage below it while the camera moves. The tracker follows a patch of the background clip
//! frame by frame (the same feature tracker the mask tracker uses) and the overlay's Motion
//! Position gets a keyframe per frame, so the overlay lands on the same spot of the picture.
//!
//! Frames are decoded and followed on a worker thread; the keyframes are written as they arrive,
//! as one undo step per job (see [`poll`]).

use filmcraft_geom::{Affine, Vec2};
use filmcraft_project::{ClipId, ParamValue, TrackKind, TrackMethod};
use filmcraft_time::Tick;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

use crate::commands::{CommandSpec, bad, bool_p, clip_p, has_seq, str_p, time_p, u64_p};
use crate::{EngineError, Result, Session};

/// A running pin-tracking job.
pub struct PendingPin {
    pub job: u64,
    /// The overlay that receives the keyframes.
    pub clip: ClipId,
    pub seq: filmcraft_project::ItemId,
    /// (the overlay's effect time, position in sequence pixels) in tracking order.
    pub keys: Arc<Mutex<Vec<(Tick, Vec2)>>>,
    applied: usize,
    epoch: u64,
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "tracking.pin",
        label: "Pin Clip to Background",
        menu: &["Clip"],
        shortcut: None,
        params: r#"{"clip":id?,"background":id?,"direction":"forward"|"backward"?,"frames":n?,"region":[x,y,w,h]?,"method":"position|positionRotation|positionScaleRotation"?,"time":ticks?,"wait":bool?}"#,
        enabled: has_seq,
        run: pin,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    }]
}

/// Longest side of the frames the tracker works on (speed; the result is in source pixels).
const TRACK_MAX_WIDTH: f64 = 960.0;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn pin(s: &mut Session, p: &Value) -> Result<Value> {
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let project = s.project.clone();
    let seq = project.sequence(seq_id).ok_or(EngineError::NoSequence)?;
    let video = |c: ClipId| seq.find_item(c).filter(|(t, _)| seq.track(*t).is_some_and(|t| t.kind == TrackKind::Video));
    let clip = match clip_p(p, "clip") {
        Some(c) => c,
        None => {
            s.state.selection.iter().copied().find(|c| video(*c).is_some()).ok_or_else(|| bad("tracking.pin", "select the clip to pin (or pass `clip`)"))?
        }
    };
    let (otid, over) = video(clip).ok_or_else(|| bad("tracking.pin", "the clip to pin must be a video clip"))?;
    let over = over.clone();
    let ph = time_p(s, p, "").unwrap_or(s.playhead()).clamp(over.start, over.end() - Tick(1));
    // the background: the one asked for, else the nearest clip below that is under the playhead
    let bg = match clip_p(p, "background") {
        Some(b) => video(b).map(|(_, i)| i.clone()).ok_or_else(|| bad("tracking.pin", "the background must be a video clip"))?,
        None => {
            let at = seq.video_tracks.iter().position(|t| t.id == otid).unwrap_or(0);
            seq.video_tracks[..at]
                .iter()
                .rev()
                .filter(|t| t.enabled)
                .find_map(|t| t.items.iter().find(|i| i.start <= ph && ph < i.end()))
                .cloned()
                .ok_or_else(|| bad("tracking.pin", "no clip below to pin to under the playhead"))?
        }
    };
    if bg.id == over.id {
        return Err(bad("tracking.pin", "a clip can't be pinned to itself"));
    }
    if s.pin_jobs.iter().any(|j| j.clip == clip) {
        return Err(bad("tracking.pin", "this clip is already being pinned"));
    }
    let method = match str_p(p, "method") {
        Some(m) => TrackMethod::from_name(m).ok_or_else(|| bad("tracking.pin", format!("unknown method `{m}`")))?,
        None => TrackMethod::Position,
    };
    let backward = match str_p(p, "direction").unwrap_or("forward") {
        "forward" => false,
        "backward" => true,
        d => return Err(bad("tracking.pin", format!("direction `{d}`: forward or backward"))),
    };
    let fd = seq.settings.frame_rate.frame_duration();
    // frames both clips cover from the playhead
    let room = if backward { (ph - over.start.max(bg.start)).0 / fd.0.max(1) } else { (over.end().min(bg.end()) - ph).0 / fd.0.max(1) - 1 };
    let steps = match u64_p(p, "frames") {
        Some(n) => (n as i64).min(room),
        None => room,
    }
    .max(0) as usize;
    if steps == 0 {
        return Err(bad("tracking.pin", "no frames to track: the clips need to overlap past the playhead"));
    }
    let src = s.source(bg.item).ok_or_else(|| EngineError::Other("the background has no media to track".into()))?;
    let size = filmcraft_render::source_size(&project, bg.item).ok_or_else(|| bad("tracking.pin", "the background has no picture"))?;
    let par = filmcraft_render::source_par(&project, bg.item);
    let place = |t: Tick| filmcraft_render::motion_matrix(seq, &bg, size, par, bg.effect_time_at(t));
    // the spot to pin: where the overlay's anchor is now, in the background's own pixels
    let mt_over = over.effect_time_at(ph);
    let pos = over
        .effect("motion")
        .map(|m| m.vec2_at("position", mt_over))
        .filter(|v| !v.x.is_nan())
        .unwrap_or(Vec2::new(seq.settings.width as f64 / 2.0, seq.settings.height as f64 / 2.0));
    let to_source = place(ph).inverse().ok_or_else(|| bad("tracking.pin", "the background is scaled to nothing"))?;
    let spot = to_source.apply(pos);
    // the patch that is followed, in the background's pixels: the whole picture unless given
    let (w, h) = (size.0 as f64, size.1 as f64);
    let rect = match p.get("region").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()) {
        Some(r) if r.len() == 4 && r[2] > 8.0 && r[3] > 8.0 => (r[0], r[1], r[2], r[3]),
        Some(_) => return Err(bad("tracking.pin", "`region` is [x, y, width, height] in the background's pixels")),
        None => (w * 0.05, h * 0.05, w * 0.9, h * 0.9),
    };
    let region0 =
        vec![Vec2::new(rect.0, rect.1), Vec2::new(rect.0 + rect.2, rect.1), Vec2::new(rect.0 + rect.2, rect.1 + rect.3), Vec2::new(rect.0, rect.1 + rect.3)];
    let scale = (TRACK_MAX_WIDTH / size.0.max(1) as f64).min(1.0) as f32;
    let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
    let label = format!("Pin clip to background ({})", if backward { "backward" } else { "forward" });
    let job = crate::Job { id, label, progress: Default::default(), result: Default::default() };
    job.progress.total.store(steps as u64, std::sync::atomic::Ordering::Relaxed);
    let keys: Arc<Mutex<Vec<(Tick, Vec2)>>> = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), keys.clone());
    let (over_c, bg_c, seq_c) = (over.clone(), bg.clone(), seq.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let place = |t: Tick| filmcraft_render::motion_matrix(&seq_c, &bg_c, size, par, bg_c.effect_time_at(t));
        let gray = |t: Tick| -> Option<(filmcraft_render::track::Prepared, f64)> {
            let f = src.video_frame(filmcraft_media::FrameRequest { time: bg_c.source_time_at(t), scale }).ok()?;
            let g = filmcraft_render::track::Gray::from_rgba8(f.width as usize, f.height as usize, &f.to_rgba8());
            Some((filmcraft_render::track::Prepared::new(g), f.width as f64 / size.0.max(1) as f64))
        };
        let (mut spot, mut region) = (spot, region0);
        let mut err: Option<String> = None;
        let mut done = 0u64;
        match gray(ph) {
            None => err = Some("can't decode the background".into()),
            Some((mut prev, mut k_prev)) => {
                lock(&out).push((over_c.effect_time_at(ph), pos));
                for step in 1..=steps {
                    if prog.cancel.load(Ordering::Relaxed) {
                        err = Some("stopped".into());
                        break;
                    }
                    let t = if backward { ph - Tick(fd.0 * step as i64) } else { ph + Tick(fd.0 * step as i64) };
                    let Some((next, k)) = gray(t) else {
                        err = Some(format!("can't decode frame {step}"));
                        break;
                    };
                    let poly: Vec<Vec2> = region.iter().map(|q| *q * k_prev).collect();
                    let Some(st) = filmcraft_render::track::track_step(&prev, &next, &poly, method) else {
                        err = Some(format!("lost track after {} frame(s): not enough detail in the tracked area", step - 1));
                        break;
                    };
                    // frame pixels → background pixels
                    let m = Affine::scale(1.0 / k, 1.0 / k).then_apply(&st.transform).then_apply(&Affine::scale(k_prev, k_prev));
                    spot = m.apply(spot);
                    region = region.iter().map(|q| m.apply(*q)).collect();
                    lock(&out).push((over_c.effect_time_at(t), place(t).apply(spot)));
                    done += 1;
                    prog.done.store(done, Ordering::Relaxed);
                    *lock(&prog.status) = format!("Frame {step} of {steps} · {} features", st.inliers);
                    prev = next;
                    k_prev = k;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let r = match &err {
            Some(e) if e != "stopped" => Err(e.clone()),
            _ => Ok(filmcraft_export::Report {
                path: String::new(),
                frames: done,
                seconds: secs,
                bytes: 0,
                render_fps: done as f64 / secs.max(1e-6),
                ..Default::default()
            }),
        };
        *lock(&prog.status) = match &err {
            Some(e) => format!("{e} ({done} frame(s) tracked)"),
            None => format!("Pinned over {done} frame(s) in {secs:.1}s"),
        };
        prog.finished.store(true, Ordering::Relaxed);
        *lock(&res) = Some(r);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.pin_jobs.push(PendingPin { job: id, clip, seq: seq_id, keys, applied: 0, epoch: s.document_epoch });
    if bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32") {
        run();
        poll(s);
    } else {
        std::thread::Builder::new().name("filmcraft-pin-track".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    }
    let st = s.jobs.iter().find(|j| j.id == id).map(crate::Job::to_json).unwrap_or(Value::Null);
    Ok(json!({"job": id, "frames": steps, "background": bg.id.0, "status": st}))
}

/// Cancel and drop every pending pin job (the project was replaced).
pub fn discard_jobs(s: &mut Session) {
    use std::sync::atomic::Ordering;
    for pj in std::mem::take(&mut s.pin_jobs) {
        if let Some(j) = s.jobs.iter().find(|j| j.id == pj.job) {
            j.progress.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Write newly tracked positions as Motion Position keyframes (one merged undo step per job) and
/// drop finished jobs.
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.pin_jobs.len() {
        let job = s.pin_jobs[i].job;
        let cancel = |s: &Session| {
            if let Some(j) = s.jobs.iter().find(|j| j.id == job) {
                j.progress.cancel.store(true, Ordering::Relaxed);
            }
        };
        if s.pin_jobs[i].epoch != s.document_epoch {
            s.error_toast("tracking.pin", "the project was replaced; tracking stopped");
            cancel(s);
            s.pin_jobs.remove(i);
            continue;
        }
        let finished = s.jobs.iter().find(|j| j.id == job).is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let new: Vec<(Tick, Vec2)> = {
            let pj = &s.pin_jobs[i];
            lock(&pj.keys)[pj.applied..].to_vec()
        };
        if !new.is_empty() {
            let n_new = new.len();
            let (clip, seq_id) = (s.pin_jobs[i].clip, s.pin_jobs[i].seq);
            let r = s.edit_merged("Pin Clip", &format!("pin-track-{job}"), move |pr, _| {
                let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
                let m = it.effect_mut("motion").ok_or_else(|| bad("tracking.pin", "the clip has no Motion effect"))?;
                let prm = m.param_mut("position").ok_or_else(|| bad("tracking.pin", "Motion has no Position"))?;
                for (t, v) in new {
                    prm.put_keyframe(t, ParamValue::Vec2(v));
                }
                Ok(())
            });
            match r {
                Ok(()) => s.pin_jobs[i].applied += n_new,
                Err(e) => {
                    s.error_toast("tracking.pin", e.to_string());
                    cancel(s);
                    s.pin_jobs.remove(i);
                    continue;
                }
            }
        }
        let total = lock(&s.pin_jobs[i].keys).len();
        if finished && s.pin_jobs[i].applied >= total {
            s.pin_jobs.remove(i);
            continue;
        }
        i += 1;
    }
}
