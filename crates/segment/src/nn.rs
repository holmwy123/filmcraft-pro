// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! The layers SAM 2 is built from, as plain tensors with forward functions.

use burn::tensor::activation::{gelu, relu, sigmoid};
use burn::tensor::module::{attention, conv_transpose2d, conv2d, layer_norm, linear};
use burn::tensor::ops::{AttentionModuleOptions, ConvOptions, ConvTransposeOptions};
use burn::tensor::{Device, Tensor};

use crate::Result;
use crate::weights::Weights;

/// `y = x Wᵀ + b` with the reference's `[out, in]` weight kept as burn's `[in, out]`.
#[derive(Clone)]
pub struct Linear {
    w: Tensor<2>,
    b: Option<Tensor<1>>,
}

impl Linear {
    pub fn load(ws: &Weights, p: &str, d: &Device) -> Result<Self> {
        let w: Tensor<2> = ws.tensor(&format!("{p}.weight"), d)?;
        let b = if ws.contains(&format!("{p}.bias")) { Some(ws.tensor(&format!("{p}.bias"), d)?) } else { None };
        Ok(Self { w: w.transpose(), b })
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        linear(x, self.w.clone(), self.b.clone())
    }
}

/// Layer normalisation over the last dimension.
#[derive(Clone)]
pub struct LayerNorm {
    g: Tensor<1>,
    b: Tensor<1>,
    eps: f64,
}

impl LayerNorm {
    pub fn load(ws: &Weights, p: &str, eps: f64, d: &Device) -> Result<Self> {
        Ok(Self { g: ws.tensor(&format!("{p}.weight"), d)?, b: ws.tensor(&format!("{p}.bias"), d)?, eps })
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        layer_norm(x, self.g.clone(), Some(self.b.clone()), self.eps)
    }

    /// Over the channels of an NCHW map (the reference's `LayerNorm2d`).
    pub fn forward_2d(&self, x: Tensor<4>) -> Tensor<4> {
        self.forward(x.permute([0, 2, 3, 1])).permute([0, 3, 1, 2])
    }
}

#[derive(Clone)]
pub struct Conv2d {
    w: Tensor<4>,
    b: Option<Tensor<1>>,
    stride: usize,
    pad: usize,
    groups: usize,
}

impl Conv2d {
    pub fn load(ws: &Weights, p: &str, stride: usize, pad: usize, groups: usize, d: &Device) -> Result<Self> {
        let b = if ws.contains(&format!("{p}.bias")) { Some(ws.tensor(&format!("{p}.bias"), d)?) } else { None };
        Ok(Self { w: ws.tensor(&format!("{p}.weight"), d)?, b, stride, pad, groups })
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let o = ConvOptions::new([self.stride; 2], [self.pad; 2], [1, 1], self.groups);
        conv2d(x, self.w.clone(), self.b.clone(), o)
    }
}

/// A transposed convolution (kernel = stride, no padding: SAM's 2× upscaling).
#[derive(Clone)]
pub struct ConvT2d {
    w: Tensor<4>,
    b: Option<Tensor<1>>,
    stride: usize,
}

impl ConvT2d {
    pub fn load(ws: &Weights, p: &str, stride: usize, d: &Device) -> Result<Self> {
        let b = if ws.contains(&format!("{p}.bias")) { Some(ws.tensor(&format!("{p}.bias"), d)?) } else { None };
        Ok(Self { w: ws.tensor(&format!("{p}.weight"), d)?, b, stride })
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let o = ConvTransposeOptions::new([self.stride; 2], [0, 0], [0, 0], [1, 1], 1);
        conv_transpose2d(x, self.w.clone(), self.b.clone(), o)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Relu,
    Gelu,
}

impl Act {
    pub fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Act::Relu => relu(x),
            Act::Gelu => gelu(x),
        }
    }
}

/// The reference's `MLP`: linear layers with an activation between them.
#[derive(Clone)]
pub struct Mlp {
    layers: Vec<Linear>,
    act: Act,
    sigmoid_out: bool,
}

impl Mlp {
    pub fn load(ws: &Weights, p: &str, n: usize, act: Act, sigmoid_out: bool, d: &Device) -> Result<Self> {
        let layers = (0..n).map(|i| Linear::load(ws, &format!("{p}.layers.{i}"), d)).collect::<Result<_>>()?;
        Ok(Self { layers, act, sigmoid_out })
    }

    pub fn forward<const D: usize>(&self, mut x: Tensor<D>) -> Tensor<D> {
        let n = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(x);
            if i + 1 < n {
                x = self.act.apply(x);
            }
        }
        if self.sigmoid_out { sigmoid(x) } else { x }
    }
}

/// Scaled dot-product attention over `[batch, heads, tokens, dim]`.
pub fn sdpa(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
    attention(q, k, v, None, None, AttentionModuleOptions::default())
}

/// The reference's `Attention` (with optional down-projection and key/value input width).
#[derive(Clone)]
pub struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    pub heads: usize,
}

impl Attention {
    pub fn load(ws: &Weights, p: &str, heads: usize, d: &Device) -> Result<Self> {
        Ok(Self {
            q: Linear::load(ws, &format!("{p}.q_proj"), d)?,
            k: Linear::load(ws, &format!("{p}.k_proj"), d)?,
            v: Linear::load(ws, &format!("{p}.v_proj"), d)?,
            out: Linear::load(ws, &format!("{p}.out_proj"), d)?,
            heads,
        })
    }

    /// `[b, n, c] → [b, heads, n, c/heads]`
    pub fn split(&self, x: Tensor<3>) -> Tensor<4> {
        let [b, n, c] = x.dims();
        x.reshape([b, n, self.heads, c / self.heads]).swap_dims(1, 2)
    }

    pub fn join(x: Tensor<4>) -> Tensor<3> {
        let [b, h, n, c] = x.dims();
        x.swap_dims(1, 2).reshape([b, n, h * c])
    }

    pub fn project(&self, q: Tensor<3>, k: Tensor<3>, v: Tensor<3>) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        (self.split(self.q.forward(q)), self.split(self.k.forward(k)), self.split(self.v.forward(v)))
    }

    pub fn output(&self, x: Tensor<4>) -> Tensor<3> {
        self.out.forward(Self::join(x))
    }

    pub fn forward(&self, q: Tensor<3>, k: Tensor<3>, v: Tensor<3>) -> Tensor<3> {
        let (q, k, v) = self.project(q, k, v);
        self.output(sdpa(q, k, v))
    }
}
