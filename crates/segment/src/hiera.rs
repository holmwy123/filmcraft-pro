// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! The image encoder: the Hiera trunk (multi-scale windowed attention) and the FPN neck.

use burn::tensor::module::{interpolate, max_pool2d};

/// PyTorch's bicubic resize (`align_corners=False`, A = −0.75, edges clamped) of `c` planes.
fn bicubic(src: &[f32], c: usize, (ih, iw): (usize, usize), (oh, ow): (usize, usize)) -> Vec<f32> {
    let cubic = |x: f32| {
        let a = -0.75f32;
        let x = x.abs();
        if x <= 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    };
    let taps = |o: usize, n_in: usize, n_out: usize| -> [(usize, f32); 4] {
        let src = (o as f32 + 0.5) * n_in as f32 / n_out as f32 - 0.5;
        let f = src.floor();
        let t = src - f;
        let at = |k: i64| ((f as i64 + k).clamp(0, n_in as i64 - 1)) as usize;
        [(at(-1), cubic(t + 1.0)), (at(0), cubic(t)), (at(1), cubic(1.0 - t)), (at(2), cubic(2.0 - t))]
    };
    let mut out = vec![0f32; c * oh * ow];
    if src.len() < c * ih * iw {
        return out;
    }
    for y in 0..oh {
        let ty = taps(y, ih, oh);
        for x in 0..ow {
            let tx = taps(x, iw, ow);
            for ch in 0..c {
                let plane = &src[ch * ih * iw..(ch + 1) * ih * iw];
                let mut v = 0f32;
                for (sy, wy) in ty {
                    for (sx, wx) in tx {
                        v += plane[sy * iw + sx] * wy * wx;
                    }
                }
                out[ch * oh * ow + y * ow + x] = v;
            }
        }
    }
    out
}
use burn::tensor::ops::{InterpolateMode, InterpolateOptions, MaxPoolOptions};
use burn::tensor::{Device, Tensor};

use crate::Result;
use crate::nn::{Act, Conv2d, LayerNorm, Linear, Mlp, sdpa};
use crate::weights::Weights;

/// A trunk's shape (the `trunk` section of a SAM 2.1 config).
#[derive(Clone, Debug, PartialEq)]
pub struct TrunkConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub stages: Vec<usize>,
    pub global_att_blocks: Vec<usize>,
    pub window_spec: Vec<usize>,
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj_attn: Linear,
    norm2: LayerNorm,
    mlp: Mlp,
    /// Present when the block widens the channels.
    proj: Option<Linear>,
    heads: usize,
    dim_out: usize,
    window: usize,
    /// Halves the resolution (the first block of stages 2–4).
    q_pool: bool,
}

fn pool2(x: Tensor<4>) -> Tensor<4> {
    // NHWC → NCHW → max pool 2×2 → NHWC
    max_pool2d(x.permute([0, 3, 1, 2]), MaxPoolOptions::new([2, 2])).permute([0, 2, 3, 1])
}

/// `[b, h, w, c]` → windows `[b·nw, ws, ws, c]`, padding the bottom and right to whole windows.
fn partition(x: Tensor<4>, ws: usize) -> (Tensor<4>, (usize, usize)) {
    let [b, h, w, c] = x.dims();
    let (ph, pw) = ((ws - h % ws) % ws, (ws - w % ws) % ws);
    let x = if ph > 0 || pw > 0 { x.pad([(0, 0), (0, ph), (0, pw), (0, 0)], burn::tensor::ops::PadMode::Constant(0.0)) } else { x };
    let (hp, wp) = (h + ph, w + pw);
    let x = x.reshape([b * hp / ws, ws, wp / ws, ws * c]); // [b·hp/ws, ws, wp/ws, ws·c]
    let x = x.reshape([b * hp / ws, ws, wp / ws, ws, c]);
    let x: Tensor<5> = x.permute([0, 2, 1, 3, 4]);
    (x.reshape([b * (hp / ws) * (wp / ws), ws, ws, c]), (hp, wp))
}

fn unpartition(x: Tensor<4>, ws: usize, (hp, wp): (usize, usize), (h, w): (usize, usize)) -> Tensor<4> {
    let [n, _, _, c] = x.dims();
    let b = n / ((hp / ws) * (wp / ws));
    let x = x.reshape([b * hp / ws, wp / ws, ws, ws, c]);
    let x: Tensor<5> = x.permute([0, 2, 1, 3, 4]);
    let x = x.reshape([b, hp, wp, c]);
    if hp > h || wp > w { x.slice([0..b, 0..h, 0..w, 0..c]) } else { x }
}

impl Block {
    fn attention(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, h, w, _] = x.dims();
        let d = self.dim_out / self.heads;
        let qkv = self.qkv.forward(x).reshape([b, h * w, 3, self.heads, d]);
        let take = |i: usize| qkv.clone().narrow(2, i, 1).reshape([b, h * w, self.heads, d]);
        let (mut q, k, v) = (take(0), take(1), take(2));
        let (mut h, mut w) = (h, w);
        if self.q_pool {
            let pooled = pool2(q.reshape([b, h, w, self.dim_out]));
            [_, h, w, _] = pooled.dims();
            q = pooled.reshape([b, h * w, self.heads, d]);
        }
        let o = sdpa(q.swap_dims(1, 2), k.swap_dims(1, 2), v.swap_dims(1, 2)).swap_dims(1, 2);
        self.proj_attn.forward(o.reshape([b, h, w, self.dim_out]))
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut shortcut = x.clone();
        let x = self.norm1.forward(x);
        if let Some(p) = &self.proj {
            shortcut = p.forward(x.clone());
            if self.q_pool {
                shortcut = pool2(shortcut);
            }
        }
        let [_, h, w, _] = x.dims();
        let mut ws = self.window;
        let (mut x, mut pad) = if ws > 0 { partition(x, ws) } else { (x, (h, w)) };
        x = self.attention(x);
        let [_, sh, sw, _] = shortcut.dims();
        let (mut h, mut w) = (h, w);
        if self.q_pool {
            ws = self.window / 2;
            (h, w) = (sh, sw);
            if ws > 0 {
                pad = (h + (ws - h % ws) % ws, w + (ws - w % ws) % ws);
            }
        }
        if self.window > 0 {
            x = unpartition(x, ws, pad, (h, w));
        }
        let x = shortcut + x;
        x.clone() + self.mlp.forward(self.norm2.forward(x))
    }
}

pub struct ImageEncoder {
    patch: Conv2d,
    pos_embed: Tensor<4>,
    pos_window: Tensor<4>,
    blocks: Vec<Block>,
    stage_ends: Vec<usize>,
    /// The neck's lateral 1×1 convolutions, lowest resolution first (`neck.convs.0`).
    lateral: Vec<Conv2d>,
}

impl ImageEncoder {
    pub fn load(ws: &Weights, cfg: &TrunkConfig, d: &Device) -> Result<Self> {
        let p = "image_encoder.trunk";
        let stage_ends: Vec<usize> = (1..=cfg.stages.len()).map(|i| cfg.stages[..i].iter().sum::<usize>() - 1).collect();
        let q_pool_blocks: Vec<usize> = stage_ends[..stage_ends.len() - 1].iter().take(3).map(|e| e + 1).collect();
        let depth: usize = cfg.stages.iter().sum();
        let (mut dim, mut heads, mut stage) = (cfg.embed_dim, cfg.num_heads, 1);
        let mut blocks = Vec::new();
        for i in 0..depth {
            let mut dim_out = dim;
            let mut window = cfg.window_spec[stage - 1];
            if cfg.global_att_blocks.contains(&i) {
                window = 0;
            }
            if i > 0 && stage_ends.contains(&(i - 1)) {
                dim_out = dim * 2;
                heads *= 2;
                // (the stage's first block keeps the previous stage's window: it pools inside it)
                stage += 1;
            }
            let b = format!("{p}.blocks.{i}");
            blocks.push(Block {
                norm1: LayerNorm::load(ws, &format!("{b}.norm1"), 1e-6, d)?,
                qkv: Linear::load(ws, &format!("{b}.attn.qkv"), d)?,
                proj_attn: Linear::load(ws, &format!("{b}.attn.proj"), d)?,
                norm2: LayerNorm::load(ws, &format!("{b}.norm2"), 1e-6, d)?,
                mlp: Mlp::load(ws, &format!("{b}.mlp"), 2, Act::Gelu, false, d)?,
                proj: if dim != dim_out { Some(Linear::load(ws, &format!("{b}.proj"), d)?) } else { None },
                heads,
                dim_out,
                window,
                q_pool: q_pool_blocks.contains(&i),
            });
            dim = dim_out;
        }
        let lateral = (0..cfg.stages.len()).map(|i| Conv2d::load(ws, &format!("image_encoder.neck.convs.{i}.conv"), 1, 0, 1, d)).collect::<Result<_>>()?;
        Ok(Self {
            patch: Conv2d::load(ws, &format!("{p}.patch_embed.proj"), 4, 3, 1, d)?,
            pos_embed: ws.tensor(&format!("{p}.pos_embed"), d)?,
            pos_window: ws.tensor(&format!("{p}.pos_embed_window"), d)?,
            blocks,
            stage_ends,
            lateral,
        })
    }

    /// The background position embedding resized to the patch grid, with the window embedding
    /// tiled over it: `[1, h, w, c]`.
    fn pos(&self, h: usize, w: usize) -> Tensor<4> {
        let [_, c, bh, bw] = self.pos_embed.dims();
        let src: Vec<f32> = self.pos_embed.clone().into_data().try_to_vec::<f32>().unwrap_or_default();
        let pe = bicubic(&src, c, (bh, bw), (h, w));
        let pe = Tensor::<4>::from_data(burn::tensor::TensorData::new(pe, [1, c, h, w]), &self.pos_embed.device());
        let [_, _, wh, ww] = self.pos_window.dims();
        let tiled = self.pos_window.clone().repeat_dim(2, h.div_ceil(wh)).repeat_dim(3, w.div_ceil(ww));
        (pe + tiled.slice([0..1, 0..c, 0..h, 0..w])).permute([0, 2, 3, 1])
    }

    /// The image `[1, 3, s, s]` (normalised) → the neck's three outputs, highest resolution first
    /// (strides 4, 8 and 16), before the decoder's `conv_s0` / `conv_s1`.
    pub fn forward(&self, image: Tensor<4>) -> Vec<Tensor<4>> {
        let x = self.patch.forward(image).permute([0, 2, 3, 1]);
        let [_, h, w, _] = x.dims();
        let mut x = x + self.pos(h, w);
        let mut stages = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.forward(x);
            if self.stage_ends.contains(&i) {
                stages.push(x.clone().permute([0, 3, 1, 2]));
            }
        }
        // FPN: lateral 1×1 convs; top-down (nearest 2×) only into the two lowest resolutions
        let n = stages.len() - 1;
        let mut out: Vec<Option<Tensor<4>>> = vec![None; stages.len()];
        let mut prev: Option<Tensor<4>> = None;
        for i in (0..=n).rev() {
            let lat = self.lateral[n - i].forward(stages[i].clone());
            let cur = match (&prev, i >= n - 1) {
                (Some(p), true) => {
                    let [_, _, ph, pw] = p.dims();
                    lat + interpolate(p.clone(), InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([ph * 2, pw * 2]))
                }
                _ => lat,
            };
            out[i] = Some(cur.clone());
            prev = Some(cur);
        }
        // the lowest resolution is dropped ("scalp")
        out.into_iter().flatten().take(n).collect()
    }
}
