// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! SAM's prompt encoder: clicks as tokens (random-Fourier position encoding plus a learned
//! embedding per kind) and an optional mask prompt as a dense map.

use std::f64::consts::PI;

use burn::tensor::{Device, Tensor, TensorData};

use crate::Result;
use crate::nn::{Act, Conv2d, LayerNorm};
use crate::weights::Weights;

pub struct PromptEncoder {
    gauss: Tensor<2>,
    point: [Tensor<2>; 4],
    not_a_point: Tensor<2>,
    no_mask: Tensor<2>,
    down: (Conv2d, LayerNorm, Conv2d, LayerNorm, Conv2d),
    /// The model's input size (square).
    pub image_size: usize,
}

impl PromptEncoder {
    pub fn load(ws: &Weights, image_size: usize, d: &Device) -> Result<Self> {
        let p = "sam_prompt_encoder";
        let e = |i: usize| ws.tensor::<2>(&format!("{p}.point_embeddings.{i}.weight"), d);
        Ok(Self {
            gauss: ws.tensor(&format!("{p}.pe_layer.positional_encoding_gaussian_matrix"), d)?,
            point: [e(0)?, e(1)?, e(2)?, e(3)?],
            not_a_point: ws.tensor(&format!("{p}.not_a_point_embed.weight"), d)?,
            no_mask: ws.tensor(&format!("{p}.no_mask_embed.weight"), d)?,
            down: (
                Conv2d::load(ws, &format!("{p}.mask_downscaling.0"), 2, 0, 1, d)?,
                LayerNorm::load(ws, &format!("{p}.mask_downscaling.1"), 1e-6, d)?,
                Conv2d::load(ws, &format!("{p}.mask_downscaling.3"), 2, 0, 1, d)?,
                LayerNorm::load(ws, &format!("{p}.mask_downscaling.4"), 1e-6, d)?,
                Conv2d::load(ws, &format!("{p}.mask_downscaling.6"), 1, 0, 1, d)?,
            ),
            image_size,
        })
    }

    /// Coordinates in `[0, 1]`, `[n, 2]` → `[n, c]`.
    fn encode(&self, xy01: Tensor<2>) -> Tensor<2> {
        let c = (xy01 * 2.0 - 1.0).matmul(self.gauss.clone()) * (2.0 * PI);
        Tensor::cat(vec![c.clone().sin(), c.cos()], 1)
    }

    /// The position encoding of every cell of an `h × w` grid: `[1, c, h, w]`.
    pub fn dense_pe(&self, h: usize, w: usize, d: &Device) -> Tensor<4> {
        let mut xy = Vec::with_capacity(h * w * 2);
        for y in 0..h {
            for x in 0..w {
                xy.push((x as f32 + 0.5) / w as f32);
                xy.push((y as f32 + 0.5) / h as f32);
            }
        }
        let pe = self.encode(Tensor::from_data(TensorData::new(xy, [h * w, 2]), d));
        let [_, c] = pe.dims();
        pe.reshape([h, w, c]).permute([2, 0, 1]).unsqueeze_dim(0)
    }

    /// Clicks (model-input pixels) with labels (1 add, 0 remove, 2/3 box corners) → `[1, n+1, c]`
    /// (a padding point is added, as the reference does without a box).
    pub fn sparse(&self, points: &[(f32, f32, i32)], d: &Device) -> Tensor<3> {
        let mut pts: Vec<(f32, f32, i32)> = points.to_vec();
        pts.push((0.0, 0.0, -1));
        let s = self.image_size as f32;
        let xy: Vec<f32> = pts.iter().flat_map(|(x, y, _)| [(x + 0.5) / s, (y + 0.5) / s]).collect();
        let pe = self.encode(Tensor::from_data(TensorData::new(xy, [pts.len(), 2]), d));
        let rows: Vec<Tensor<2>> = pts
            .iter()
            .enumerate()
            .map(|(i, (_, _, l))| {
                let row = pe.clone().narrow(0, i, 1);
                match *l {
                    -1 => self.not_a_point.clone(),
                    l @ 0..=3 => row + self.point[l as usize].clone(),
                    _ => row,
                }
            })
            .collect();
        Tensor::cat(rows, 0).unsqueeze_dim(0)
    }

    /// The dense prompt: the "no mask" embedding everywhere, or a mask prompt (logits at 4× the
    /// embedding's size) downscaled into it. `[1, c, h, w]`.
    pub fn dense(&self, mask: Option<Tensor<4>>, h: usize, w: usize) -> Tensor<4> {
        match mask {
            Some(m) => {
                let (c0, l0, c1, l1, c2) = &self.down;
                let x = Act::Gelu.apply(l0.forward_2d(c0.forward(m)));
                let x = Act::Gelu.apply(l1.forward_2d(c1.forward(x)));
                c2.forward(x)
            }
            None => {
                let [_, c] = self.no_mask.dims();
                self.no_mask.clone().reshape([1, c, 1, 1]).expand([1, c, h, w])
            }
        }
    }
}
