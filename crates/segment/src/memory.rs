// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! SAM 2's video memory: the memory encoder (a frame's features fused with its mask), memory
//! attention (the current frame attending to remembered frames and object pointers, with axial
//! rotary position encoding) and the sine position encodings they use.

use burn::tensor::{Device, Tensor, TensorData};

use crate::Result;
use crate::nn::{Act, Attention, Conv2d, LayerNorm, Linear, sdpa};
use crate::weights::Weights;

/// The 2-D sine position encoding (`PositionEmbeddingSine`, normalised): `[1, feats, h, w]`.
pub fn sine_pe_2d(feats: usize, h: usize, w: usize, d: &Device) -> Tensor<4> {
    let half = feats / 2;
    let scale = 2.0 * std::f64::consts::PI;
    let dim_t: Vec<f64> = (0..half).map(|i| 10000f64.powf(2.0 * (i / 2) as f64 / half as f64)).collect();
    let mut out = vec![0f32; feats * h * w];
    for y in 0..h {
        let ye = (y + 1) as f64 / (h as f64 + 1e-6) * scale;
        for x in 0..w {
            let xe = (x + 1) as f64 / (w as f64 + 1e-6) * scale;
            for i in 0..half {
                let (py, px) = (ye / dim_t[i], xe / dim_t[i]);
                let (vy, vx) = if i % 2 == 0 { (py.sin(), px.sin()) } else { (py.cos(), px.cos()) };
                // channels: the y half then the x half
                out[i * h * w + y * w + x] = vy as f32;
                out[(half + i) * h * w + y * w + x] = vx as f32;
            }
        }
    }
    Tensor::from_data(TensorData::new(out, [1, feats, h, w]), d)
}

/// The 1-D sine encoding of positions (`get_1d_sine_pe`): `[n, dim]`.
pub fn sine_pe_1d(pos: &[f32], dim: usize, d: &Device) -> Tensor<2> {
    let half = dim / 2;
    let mut out = vec![0f32; pos.len() * dim];
    for (n, p) in pos.iter().enumerate() {
        for i in 0..half {
            let t = 10000f64.powf(2.0 * (i / 2) as f64 / half as f64);
            let v = f64::from(*p) / t;
            out[n * dim + i] = v.sin() as f32;
            out[n * dim + half + i] = v.cos() as f32;
        }
    }
    Tensor::from_data(TensorData::new(out, [pos.len(), dim]), d)
}

/// The axial rotary encoding of an `w × h` grid for `dim`-wide heads: cos and sin, `[h·w, dim/2]`.
fn axial_rope(dim: usize, w: usize, h: usize, d: &Device) -> (Tensor<2>, Tensor<2>) {
    let n = dim / 4;
    let freqs: Vec<f64> = (0..n).map(|i| 1.0 / 10000f64.powf((i * 4) as f64 / dim as f64)).collect();
    let (mut c, mut s) = (Vec::with_capacity(w * h * dim / 2), Vec::with_capacity(w * h * dim / 2));
    for t in 0..w * h {
        let (tx, ty) = ((t % w) as f64, (t / w) as f64);
        for f in &freqs {
            c.push((tx * f).cos() as f32);
            s.push((tx * f).sin() as f32);
        }
        for f in &freqs {
            c.push((ty * f).cos() as f32);
            s.push((ty * f).sin() as f32);
        }
    }
    (Tensor::from_data(TensorData::new(c, [w * h, dim / 2]), d), Tensor::from_data(TensorData::new(s, [w * h, dim / 2]), d))
}

/// Rotate pairs of `x` `[b, heads, n, dim]` by the grid's angles (tiled when `n` is a multiple of
/// the grid's size).
fn rotate(x: Tensor<4>, cos: &Tensor<2>, sin: &Tensor<2>) -> Tensor<4> {
    let [b, hh, n, dim] = x.dims();
    let [g, _] = cos.dims();
    let reps = n / g.max(1);
    let (c, s) = if reps > 1 { (cos.clone().repeat_dim(0, reps), sin.clone().repeat_dim(0, reps)) } else { (cos.clone(), sin.clone()) };
    let (c, s) = (c.reshape([1, 1, n, dim / 2]), s.reshape([1, 1, n, dim / 2]));
    let pairs = x.reshape([b, hh, n, dim / 2, 2]);
    let a = pairs.clone().narrow(4, 0, 1).reshape([b, hh, n, dim / 2]);
    let bb = pairs.narrow(4, 1, 1).reshape([b, hh, n, dim / 2]);
    let ra = a.clone() * c.clone() - bb.clone() * s.clone();
    let rb = a * s + bb * c;
    Tensor::stack::<5>(vec![ra, rb], 4).reshape([b, hh, n, dim])
}

struct Layer {
    self_attn: Attention,
    cross: Attention,
    lin1: Linear,
    lin2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
}

pub struct MemoryAttention {
    layers: Vec<Layer>,
    norm: LayerNorm,
    rope: (Tensor<2>, Tensor<2>),
}

impl MemoryAttention {
    pub fn load(ws: &Weights, d_model: usize, grid: usize, d: &Device) -> Result<Self> {
        let mut layers = Vec::new();
        let mut i = 0;
        while ws.contains(&format!("memory_attention.layers.{i}.norm1.weight")) {
            let p = format!("memory_attention.layers.{i}");
            layers.push(Layer {
                self_attn: Attention::load(ws, &format!("{p}.self_attn"), 1, d)?,
                cross: Attention::load(ws, &format!("{p}.cross_attn_image"), 1, d)?,
                lin1: Linear::load(ws, &format!("{p}.linear1"), d)?,
                lin2: Linear::load(ws, &format!("{p}.linear2"), d)?,
                norm1: LayerNorm::load(ws, &format!("{p}.norm1"), 1e-5, d)?,
                norm2: LayerNorm::load(ws, &format!("{p}.norm2"), 1e-5, d)?,
                norm3: LayerNorm::load(ws, &format!("{p}.norm3"), 1e-5, d)?,
            });
            i += 1;
        }
        Ok(Self { layers, norm: LayerNorm::load(ws, "memory_attention.norm", 1e-5, d)?, rope: axial_rope(d_model, grid, grid, d) })
    }

    /// `curr` `[1, n, c]` with its position `curr_pos`; `memory` `[1, m, mem]` with `memory_pos`;
    /// the last `ptr_tokens` memory tokens are object pointers (no rotary encoding).
    pub fn forward(&self, curr: Tensor<3>, curr_pos: Tensor<3>, memory: Tensor<3>, memory_pos: Tensor<3>, ptr_tokens: usize) -> Tensor<3> {
        let (cos, sin) = &self.rope;
        let mut x = curr + curr_pos * 0.1;
        let [_, m, _] = memory.dims();
        let keys = memory.clone() + memory_pos;
        for l in &self.layers {
            // self-attention (rotary on queries and keys)
            let t = l.norm1.forward(x.clone());
            let (q, k, v) = l.self_attn.project(t.clone(), t.clone(), t);
            let o = sdpa(rotate(q, cos, sin), rotate(k, cos, sin), v);
            x = x + l.self_attn.output(o);
            // cross-attention to the memory (rotary on the spatial memory tokens only)
            let t = l.norm2.forward(x.clone());
            let (q, k, v) = l.cross.project(t, keys.clone(), memory.clone());
            let q = rotate(q, cos, sin);
            let rope_n = m - ptr_tokens;
            let k = if ptr_tokens > 0 {
                let [b, h, _, dh] = k.dims();
                let spatial = rotate(k.clone().narrow(2, 0, rope_n), cos, sin);
                Tensor::cat(vec![spatial, k.narrow(2, rope_n, ptr_tokens)], 2).reshape([b, h, m, dh])
            } else {
                rotate(k, cos, sin)
            };
            x = x + l.cross.output(sdpa(q, k, v));
            let t = l.norm3.forward(x.clone());
            x = x.clone() + l.lin2.forward(Act::Relu.apply(l.lin1.forward(t)));
        }
        self.norm.forward(x)
    }
}

struct CxBlock {
    dw: Conv2d,
    norm: LayerNorm,
    pw1: Linear,
    pw2: Linear,
    gamma: Tensor<1>,
}

pub struct MemoryEncoder {
    down: Vec<(Conv2d, LayerNorm)>,
    down_out: Conv2d,
    pix_proj: Conv2d,
    fuser: Vec<CxBlock>,
    out_proj: Conv2d,
    pub pos: Tensor<4>,
}

impl MemoryEncoder {
    pub fn load(ws: &Weights, grid: usize, d: &Device) -> Result<Self> {
        let p = "memory_encoder";
        let mut down = Vec::new();
        let mut i = 0;
        while ws.contains(&format!("{p}.mask_downsampler.encoder.{}.weight", i + 1))
            && ws.raw(&format!("{p}.mask_downsampler.encoder.{i}.weight"))?.0.len() == 4
        {
            down.push((
                Conv2d::load(ws, &format!("{p}.mask_downsampler.encoder.{i}"), 2, 1, 1, d)?,
                LayerNorm::load(ws, &format!("{p}.mask_downsampler.encoder.{}", i + 1), 1e-6, d)?,
            ));
            i += 3;
        }
        let down_out = Conv2d::load(ws, &format!("{p}.mask_downsampler.encoder.{i}"), 1, 0, 1, d)?;
        let mut fuser = Vec::new();
        let mut j = 0;
        while ws.contains(&format!("{p}.fuser.layers.{j}.dwconv.weight")) {
            let f = format!("{p}.fuser.layers.{j}");
            let dim = ws.raw(&format!("{f}.dwconv.weight"))?.0[0];
            fuser.push(CxBlock {
                dw: Conv2d::load(ws, &format!("{f}.dwconv"), 1, 3, dim, d)?,
                norm: LayerNorm::load(ws, &format!("{f}.norm"), 1e-6, d)?,
                pw1: Linear::load(ws, &format!("{f}.pwconv1"), d)?,
                pw2: Linear::load(ws, &format!("{f}.pwconv2"), d)?,
                gamma: ws.tensor(&format!("{f}.gamma"), d)?,
            });
            j += 1;
        }
        let out_proj = Conv2d::load(ws, &format!("{p}.out_proj"), 1, 0, 1, d)?;
        let mem_dim = ws.raw(&format!("{p}.out_proj.weight"))?.0[0];
        Ok(Self {
            down,
            down_out,
            pix_proj: Conv2d::load(ws, &format!("{p}.pix_feat_proj"), 1, 0, 1, d)?,
            fuser,
            out_proj,
            pos: sine_pe_2d(mem_dim, grid, grid, d),
        })
    }

    /// The frame's raw features `[1, c, g, g]` and its mask (already squashed, at the model's
    /// input size) → the memory `[1, mem, g, g]`.
    pub fn forward(&self, pix: Tensor<4>, mask: Tensor<4>) -> Tensor<4> {
        let mut m = mask;
        for (c, n) in &self.down {
            m = Act::Gelu.apply(n.forward_2d(c.forward(m)));
        }
        let m = self.down_out.forward(m);
        let mut x = self.pix_proj.forward(pix) + m;
        for b in &self.fuser {
            let y = b.norm.forward_2d(b.dw.forward(x.clone())).permute([0, 2, 3, 1]);
            let y = b.pw2.forward(Act::Gelu.apply(b.pw1.forward(y))) * b.gamma.clone().unsqueeze_dims::<4>(&[0, 1, 2]);
            x = x + y.permute([0, 3, 1, 2]);
        }
        self.out_proj.forward(x)
    }
}
