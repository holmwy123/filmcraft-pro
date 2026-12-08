// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! The SAM 2 model as a whole: load, encode a frame, predict a mask from clicks.

use burn::tensor::{Device, Tensor, TensorData};

use crate::decoder::MaskDecoder;
use crate::hiera::{ImageEncoder, TrunkConfig};
use crate::nn::{Act, Mlp};
use crate::prompt::PromptEncoder;
use crate::weights::Weights;
use crate::{Error, Result};

/// Mask logits where the model says the object is not in the frame.
const NO_OBJECT: f32 = -1024.0;

/// A model's shape. [`Config::tiny`], [`Config::small`], [`Config::base_plus`] and
/// [`Config::large`] are the four released SAM 2.1 checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub trunk: TrunkConfig,
    pub image_size: usize,
}

impl Config {
    fn sized(embed_dim: usize, num_heads: usize, stages: [usize; 4], global: [usize; 3], window_spec: [usize; 4]) -> Self {
        Self {
            trunk: TrunkConfig { embed_dim, num_heads, stages: stages.to_vec(), global_att_blocks: global.to_vec(), window_spec: window_spec.to_vec() },
            image_size: 1024,
        }
    }
    pub fn tiny() -> Self {
        Self::sized(96, 1, [1, 2, 7, 2], [5, 7, 9], [8, 4, 14, 7])
    }
    pub fn small() -> Self {
        Self::sized(96, 1, [1, 2, 11, 2], [7, 10, 13], [8, 4, 14, 7])
    }
    pub fn base_plus() -> Self {
        Self::sized(112, 2, [2, 3, 16, 3], [12, 16, 20], [8, 4, 14, 7])
    }
    pub fn large() -> Self {
        Self::sized(144, 2, [2, 6, 36, 4], [23, 33, 43], [8, 4, 16, 8])
    }
}

/// A click: where (model-input pixels, `0..image_size`) and whether it adds to the mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub add: bool,
}

/// A frame run through the image encoder, ready for any number of prompts.
#[derive(Clone)]
pub struct Embedding {
    /// `[1, c, s/16, s/16]` with the "no memory" embedding added (a frame on its own).
    pub image: Tensor<4>,
    /// The stride-4 and stride-8 features after `conv_s0` / `conv_s1`.
    pub high_res: [Tensor<4>; 2],
    /// The same stride-16 features without the "no memory" embedding (the video tracker adds
    /// its memory to these instead).
    pub raw: Tensor<4>,
}

/// One prompt's answer.
pub struct Prediction {
    /// `[1, m, s/4, s/4]` mask logits (m = 3 alternatives, or 1).
    pub masks: Tensor<4>,
    /// `[1, m]` predicted IoU of each.
    pub iou: Tensor<2>,
    /// The index of the best of `masks`.
    pub best: usize,
    /// `[1, c]` the object pointer (what the tracker remembers about the object).
    pub obj_ptr: Tensor<2>,
    /// `[1, 1]` object score logit (> 0: the object is in the frame).
    pub obj_score: Tensor<2>,
}

pub struct Sam2 {
    pub config: Config,
    device: Device,
    encoder: ImageEncoder,
    prompt: PromptEncoder,
    decoder: MaskDecoder,
    no_mem_embed: Tensor<4>,
    obj_ptr_proj: Mlp,
    no_obj_ptr: Tensor<2>,
    /// The position encoding of the stride-16 grid.
    dense_pe: Tensor<4>,
}

impl Sam2 {
    pub fn load(ws: &Weights, config: Config, device: &Device) -> Result<Self> {
        let d = device;
        let prompt = PromptEncoder::load(ws, config.image_size, d)?;
        let g = config.image_size / 16;
        let dense_pe = prompt.dense_pe(g, g, d);
        let nme: Tensor<2> = ws.tensor("no_mem_embed", d)?;
        let [_, c] = nme.dims();
        Ok(Self {
            encoder: ImageEncoder::load(ws, &config.trunk, d)?,
            decoder: MaskDecoder::load(ws, d)?,
            no_mem_embed: nme.reshape([1, c, 1, 1]),
            obj_ptr_proj: Mlp::load(ws, "obj_ptr_proj", 3, Act::Relu, false, d)?,
            no_obj_ptr: ws.tensor("no_obj_ptr", d)?,
            dense_pe,
            prompt,
            config,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Encode a frame given as a normalised `[1, 3, s, s]` tensor (see [`Sam2::preprocess`]).
    pub fn encode_tensor(&self, image: Tensor<4>) -> Embedding {
        let fpn = self.encoder.forward(image);
        let s0 = self.decoder.conv_s0.forward(fpn[0].clone());
        let s1 = self.decoder.conv_s1.forward(fpn[1].clone());
        let raw = fpn[2].clone();
        Embedding { image: raw.clone() + self.no_mem_embed.clone(), high_res: [s0, s1], raw }
    }

    /// An RGB8 frame (`w × h`, rows top first) resized to the model's input and normalised with
    /// the ImageNet mean and deviation, as the reference's transform does.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize) -> Result<Tensor<4>> {
        if w == 0 || h == 0 || rgb.len() < w * h * 3 {
            return Err(Error::Input(format!("a {w}×{h} frame needs {} bytes, got {}", w * h * 3, rgb.len())));
        }
        let s = self.config.image_size;
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut out = vec![0f32; 3 * s * s];
        // area-weighted (box) resampling down, bilinear up: close to an antialiased bilinear resize
        let (sx, sy) = (w as f32 / s as f32, h as f32 / s as f32);
        for oy in 0..s {
            let (y0, y1) = (oy as f32 * sy, (oy as f32 + 1.0) * sy);
            for ox in 0..s {
                let (x0, x1) = (ox as f32 * sx, (ox as f32 + 1.0) * sx);
                let mut acc = [0f32; 3];
                let mut wsum = 0f32;
                if sx >= 1.0 && sy >= 1.0 {
                    for iy in (y0.floor() as usize)..(y1.ceil() as usize).min(h) {
                        let fy = ((iy + 1) as f32).min(y1) - (iy as f32).max(y0);
                        for ix in (x0.floor() as usize)..(x1.ceil() as usize).min(w) {
                            let fx = ((ix + 1) as f32).min(x1) - (ix as f32).max(x0);
                            let k = fx * fy;
                            let i = (iy * w + ix) * 3;
                            for c in 0..3 {
                                acc[c] += f32::from(rgb[i + c]) * k;
                            }
                            wsum += k;
                        }
                    }
                } else {
                    let (fx, fy) = (((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32), ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32));
                    let (ix, iy) = (fx.floor() as usize, fy.floor() as usize);
                    let (tx, ty) = (fx - ix as f32, fy - iy as f32);
                    for (dy, wy) in [(0, 1.0 - ty), (1, ty)] {
                        for (dx, wx) in [(0, 1.0 - tx), (1, tx)] {
                            let i = ((iy + dy).min(h - 1) * w + (ix + dx).min(w - 1)) * 3;
                            for c in 0..3 {
                                acc[c] += f32::from(rgb[i + c]) * wx * wy;
                            }
                            wsum += wx * wy;
                        }
                    }
                }
                for c in 0..3 {
                    out[c * s * s + oy * s + ox] = (acc[c] / wsum.max(1e-6) / 255.0 - mean[c]) / std[c];
                }
            }
        }
        Ok(Tensor::from_data(TensorData::new(out, [1, 3, s, s]), &self.device))
    }

    /// Masks for `points` on an encoded frame. `mask` is an optional previous mask's logits
    /// (`[1, 1, s/4, s/4]`) as a prompt; `multimask` asks for three alternatives (best for a
    /// single click, where what was meant is ambiguous).
    pub fn predict(&self, emb: &Embedding, points: &[Point], mask: Option<Tensor<4>>, multimask: bool) -> Prediction {
        self.predict_on(emb.image.clone(), &emb.high_res, points, mask, multimask)
    }

    pub(crate) fn predict_on(&self, image: Tensor<4>, high_res: &[Tensor<4>; 2], points: &[Point], mask: Option<Tensor<4>>, multimask: bool) -> Prediction {
        let pts: Vec<(f32, f32, i32)> = points.iter().map(|p| (p.x, p.y, i32::from(p.add))).collect();
        let sparse = if pts.is_empty() {
            // no clicks: one padding point, as the reference does
            self.prompt.sparse(&[], &self.device).narrow(1, 0, 1)
        } else {
            self.prompt.sparse(&pts, &self.device)
        };
        let [_, _, h, w] = image.dims();
        let dense = self.prompt.dense(mask, h, w);
        let out = self.decoder.forward(image + dense, self.dense_pe.clone(), sparse, high_res.clone());
        // a frame without the object: every logit says "not here"
        let appearing = out.obj_score.clone().greater_elem(0.0);
        let [_, n, mh, mw] = out.masks.dims();
        let gate = appearing.clone().reshape([1, 1, 1, 1]).expand([1, n, mh, mw]);
        let masks = out.masks.clone().mask_fill(gate.bool_not(), NO_OBJECT);
        let (masks, iou, tokens) = if multimask {
            (masks.narrow(1, 1, 3), out.iou.narrow(1, 1, 3), out.mask_tokens.narrow(1, 1, 3))
        } else {
            (masks.narrow(1, 0, 1), out.iou.narrow(1, 0, 1), out.mask_tokens.narrow(1, 0, 1))
        };
        let best = if multimask { argmax_row(&iou) } else { 0 };
        let token = tokens.narrow(1, best, 1).squeeze_dim::<2>(1);
        let lambda = appearing.float();
        let ptr = self.obj_ptr_proj.forward(token) * lambda.clone();
        let obj_ptr = ptr + (lambda.neg() + 1.0) * self.no_obj_ptr.clone();
        Prediction { masks, iou, best, obj_ptr, obj_score: out.obj_score }
    }
}

fn argmax_row(t: &Tensor<2>) -> usize {
    let v: Vec<f32> = t.to_data().try_to_vec::<f32>().unwrap_or_default();
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0
}
