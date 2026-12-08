// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! Video tracking: one object followed through a clip, as SAM 2's video predictor does. Clicks on
//! a frame make it a conditioning frame; tracking a frame attends to the conditioning frames, the
//! six frames before it (in the direction of travel) and up to sixteen object pointers.

use std::collections::{BTreeMap, BTreeSet};

use burn::tensor::Tensor;

use crate::sam::{Embedding, Point, Sam2};

/// The most object pointers a frame attends to.
const MAX_OBJ_PTRS: usize = 16;

#[derive(Clone)]
struct FrameOut {
    /// `[1, 1, s/4, s/4]` mask logits.
    masks: Tensor<4>,
    obj_ptr: Tensor<2>,
    obj_score: f32,
    /// The frame's memory; computed when tracking starts for frames that were clicked.
    maskmem: Option<Tensor<4>>,
}

/// What one frame's tracking gives.
pub struct Tracked {
    /// `[1, 1, s/4, s/4]` mask logits (model-input space, quarter resolution).
    pub masks: Tensor<4>,
    /// > 0: the object is in the frame.
    pub obj_score: f32,
}

/// The state of tracking one object through a clip of `num_frames` frames.
pub struct Tracker {
    num_frames: usize,
    cond: BTreeMap<usize, FrameOut>,
    non_cond: BTreeMap<usize, FrameOut>,
    points: BTreeMap<usize, Vec<Point>>,
    /// Frames tracked, and whether in reverse.
    tracked: BTreeMap<usize, bool>,
    /// Clicked frames whose memory is not encoded yet.
    pending: BTreeSet<usize>,
}

impl Tracker {
    pub fn new(num_frames: usize) -> Self {
        Self { num_frames, cond: BTreeMap::new(), non_cond: BTreeMap::new(), points: BTreeMap::new(), tracked: BTreeMap::new(), pending: BTreeSet::new() }
    }

    /// The frames that have clicks.
    pub fn clicked_frames(&self) -> Vec<usize> {
        self.points.keys().copied().collect()
    }

    /// The clicks on a frame so far.
    pub fn points(&self, frame: usize) -> &[Point] {
        self.points.get(&frame).map_or(&[], Vec::as_slice)
    }

    /// Add clicks on `frame` (or replace its clicks with `replace`) and get its mask.
    pub fn click(&mut self, sam: &Sam2, frame: usize, emb: &Embedding, points: &[Point], replace: bool) -> Tracked {
        let pts = self.points.entry(frame).or_default();
        if replace {
            pts.clear();
        }
        pts.extend_from_slice(points);
        let pts = pts.clone();
        let init = !self.tracked.contains_key(&frame);
        let reverse = self.tracked.get(&frame).copied().unwrap_or(false);
        let prev = self.cond.get(&frame).or_else(|| self.non_cond.get(&frame)).map(|o| o.masks.clone().clamp(-32.0, 32.0));
        let image = if init { emb.raw.clone() + sam.no_mem_embed() } else { self.conditioned(sam, frame, emb, false, reverse) };
        let multimask = pts.len() <= 1;
        let p = sam.predict_on(image, &emb.high_res, &pts, prev, multimask);
        let (masks, obj_score) = (p.best_mask(), p.score());
        let out = FrameOut { masks, obj_ptr: p.obj_ptr, obj_score, maskmem: None };
        let r = Tracked { masks: out.masks.clone(), obj_score: out.obj_score };
        if init {
            self.cond.insert(frame, out);
        } else {
            self.non_cond.insert(frame, out);
        }
        self.pending.insert(frame);
        r
    }

    /// Remove a frame's clicks and its output; tracking runs again from the other clicks.
    pub fn clear_frame(&mut self, frame: usize) {
        self.points.remove(&frame);
        self.cond.remove(&frame);
        self.non_cond.remove(&frame);
        self.pending.remove(&frame);
        self.tracked.remove(&frame);
    }

    /// Encode the memory of frames clicked since tracking last ran (`embed` gives a frame's
    /// features). Call before tracking; [`Tracker::track`] does.
    fn prepare(&mut self, sam: &Sam2, embed: &mut dyn FnMut(usize) -> Option<Embedding>) {
        for f in std::mem::take(&mut self.pending) {
            let Some(emb) = embed(f) else { continue };
            for map in [&mut self.cond, &mut self.non_cond] {
                if let Some(o) = map.get_mut(&f) {
                    let high = sam.upsample(o.masks.clone());
                    o.maskmem = Some(sam.encode_memory(emb.raw.clone(), high, o.obj_score, true));
                }
            }
        }
        for f in self.cond.keys() {
            self.non_cond.remove(f);
        }
    }

    /// Track `frame` (`reverse` when going back through the clip). Clicked frames give their
    /// clicked mask. `embed` gives any frame's features (the frames clicked since the last call
    /// need theirs again for their memory).
    pub fn track(&mut self, sam: &Sam2, frame: usize, embed: &mut dyn FnMut(usize) -> Option<Embedding>, reverse: bool) -> Option<Tracked> {
        if self.cond.is_empty() {
            return None;
        }
        self.prepare(sam, embed);
        if let Some(o) = self.cond.get(&frame) {
            self.tracked.insert(frame, reverse);
            return Some(Tracked { masks: o.masks.clone(), obj_score: o.obj_score });
        }
        let emb = embed(frame)?;
        let image = self.conditioned(sam, frame, &emb, false, reverse);
        let p = sam.predict_on(image, &emb.high_res, &[], None, true);
        let masks = p.best_mask();
        let score = p.score();
        let maskmem = sam.encode_memory(emb.raw.clone(), sam.upsample(masks.clone()), score, false);
        self.non_cond.insert(frame, FrameOut { masks: masks.clone(), obj_ptr: p.obj_ptr, obj_score: score, maskmem: Some(maskmem) });
        self.tracked.insert(frame, reverse);
        // only the frames a next frame can attend to stay in (video) memory
        self.non_cond.retain(|t, _| t.abs_diff(frame) < MAX_OBJ_PTRS);
        Some(Tracked { masks, obj_score: score })
    }

    /// The frame's features with the memory attended to (`[1, c, g, g]`).
    fn conditioned(&self, sam: &Sam2, frame: usize, emb: &Embedding, _init: bool, reverse: bool) -> Tensor<4> {
        let num_maskmem = sam.num_maskmem();
        let mut mem: Vec<Tensor<3>> = Vec::new();
        let mut mem_pos: Vec<Tensor<3>> = Vec::new();
        let flat = |t: Tensor<4>| {
            let [b, c, h, w] = t.dims();
            t.reshape([b, c, h * w]).swap_dims(1, 2)
        };
        let mut add = |out: &FrameOut, t_pos: usize| {
            if let Some(m) = &out.maskmem {
                mem.push(flat(m.clone()));
                mem_pos.push(flat(sam.memory_pos()) + sam.maskmem_tpos(num_maskmem - t_pos - 1));
            }
        };
        for o in self.cond.values() {
            add(o, 0);
        }
        for t_pos in 1..num_maskmem {
            let t_rel = num_maskmem - t_pos;
            let prev = if reverse { frame.checked_add(t_rel) } else { frame.checked_sub(t_rel) };
            if let Some(o) = prev.and_then(|p| self.non_cond.get(&p)) {
                add(o, t_pos);
            }
        }
        // object pointers: the conditioning frames on this side, then the frames just before
        let max_ptrs = self.num_frames.clamp(1, MAX_OBJ_PTRS);
        let mut ptrs: Vec<(f32, Tensor<2>)> = self
            .cond
            .iter()
            .filter(|(t, _)| if reverse { **t >= frame } else { **t <= frame })
            .map(|(t, o)| ((frame as f32 - *t as f32) * if reverse { -1.0 } else { 1.0 }, o.obj_ptr.clone()))
            .collect();
        for t_diff in 1..max_ptrs {
            let t = if reverse {
                frame + t_diff
            } else {
                match frame.checked_sub(t_diff) {
                    Some(t) => t,
                    None => break,
                }
            };
            if t >= self.num_frames {
                break;
            }
            if let Some(o) = self.non_cond.get(&t) {
                ptrs.push((t_diff as f32, o.obj_ptr.clone()));
            }
        }
        let mut ptr_tokens = 0;
        if !ptrs.is_empty() {
            let (pos, ptrs): (Vec<f32>, Vec<Tensor<2>>) = ptrs.into_iter().unzip();
            let denom = (max_ptrs - 1).max(1) as f32;
            let pos: Vec<f32> = pos.iter().map(|p| p / denom).collect();
            let (ptr, ptr_pos) = sam.pointer_tokens(Tensor::cat(ptrs, 0), &pos);
            let [_, n, _] = ptr.dims();
            ptr_tokens = n;
            mem.push(ptr);
            mem_pos.push(ptr_pos);
        }
        if mem.is_empty() {
            return emb.raw.clone() + sam.no_mem_embed();
        }
        sam.attend_memory(emb.raw.clone(), Tensor::cat(mem, 1), Tensor::cat(mem_pos, 1), ptr_tokens)
    }
}
