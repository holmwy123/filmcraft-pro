// Ported from SAM 2 (https://github.com/facebookresearch/sam2, commit 2b90b9f5ceec),
// Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Changed: rewritten in Rust on burn by
// FilmCraft contributors.

//! SAM's mask decoder: the two-way transformer between the prompt tokens and the image, the
//! upscaling with the high-resolution features, and the mask, IoU and object-score heads.

use burn::tensor::{Device, Tensor};

use crate::Result;
use crate::nn::{Act, Attention, Conv2d, ConvT2d, LayerNorm, Mlp};
use crate::weights::Weights;

struct Block {
    self_attn: Attention,
    norm1: LayerNorm,
    t2i: Attention,
    norm2: LayerNorm,
    mlp: Mlp,
    norm3: LayerNorm,
    norm4: LayerNorm,
    i2t: Attention,
    skip_first_pe: bool,
}

pub struct MaskDecoder {
    blocks: Vec<Block>,
    final_t2i: Attention,
    norm_final: LayerNorm,
    iou_token: Tensor<2>,
    mask_tokens: Tensor<2>,
    obj_score_token: Tensor<2>,
    up1: ConvT2d,
    up_ln: LayerNorm,
    up2: ConvT2d,
    pub conv_s0: Conv2d,
    pub conv_s1: Conv2d,
    hyper: Vec<Mlp>,
    iou_head: Mlp,
    obj_head: Mlp,
}

/// What the decoder gives for one prompt.
pub struct Decoded {
    /// `[1, 4, 4h, 4w]` mask logits (token 0 the single mask, 1–3 the three alternatives).
    pub masks: Tensor<4>,
    /// `[1, 4]` predicted IoU of each.
    pub iou: Tensor<2>,
    /// `[1, 4, c]` the mask tokens after the transformer (the object pointer comes from them).
    pub mask_tokens: Tensor<3>,
    /// `[1, 1]` whether the object is in the frame (> 0).
    pub obj_score: Tensor<2>,
}

impl MaskDecoder {
    pub fn load(ws: &Weights, d: &Device) -> Result<Self> {
        let p = "sam_mask_decoder";
        let t = format!("{p}.transformer");
        let ln = |n: &str| LayerNorm::load(ws, n, 1e-5, d);
        let mut blocks = Vec::new();
        for i in 0..2 {
            let b = format!("{t}.layers.{i}");
            blocks.push(Block {
                self_attn: Attention::load(ws, &format!("{b}.self_attn"), 8, d)?,
                norm1: ln(&format!("{b}.norm1"))?,
                t2i: Attention::load(ws, &format!("{b}.cross_attn_token_to_image"), 8, d)?,
                norm2: ln(&format!("{b}.norm2"))?,
                mlp: Mlp::load(ws, &format!("{b}.mlp"), 2, Act::Relu, false, d)?,
                norm3: ln(&format!("{b}.norm3"))?,
                norm4: ln(&format!("{b}.norm4"))?,
                i2t: Attention::load(ws, &format!("{b}.cross_attn_image_to_token"), 8, d)?,
                skip_first_pe: i == 0,
            });
        }
        Ok(Self {
            blocks,
            final_t2i: Attention::load(ws, &format!("{t}.final_attn_token_to_image"), 8, d)?,
            norm_final: ln(&format!("{t}.norm_final_attn"))?,
            iou_token: ws.tensor(&format!("{p}.iou_token.weight"), d)?,
            mask_tokens: ws.tensor(&format!("{p}.mask_tokens.weight"), d)?,
            obj_score_token: ws.tensor(&format!("{p}.obj_score_token.weight"), d)?,
            up1: ConvT2d::load(ws, &format!("{p}.output_upscaling.0"), 2, d)?,
            up_ln: LayerNorm::load(ws, &format!("{p}.output_upscaling.1"), 1e-6, d)?,
            up2: ConvT2d::load(ws, &format!("{p}.output_upscaling.3"), 2, d)?,
            conv_s0: Conv2d::load(ws, &format!("{p}.conv_s0"), 1, 0, 1, d)?,
            conv_s1: Conv2d::load(ws, &format!("{p}.conv_s1"), 1, 0, 1, d)?,
            hyper: (0..4).map(|i| Mlp::load(ws, &format!("{p}.output_hypernetworks_mlps.{i}"), 3, Act::Relu, false, d)).collect::<Result<_>>()?,
            iou_head: Mlp::load(ws, &format!("{p}.iou_prediction_head"), 3, Act::Relu, true, d)?,
            obj_head: Mlp::load(ws, &format!("{p}.pred_obj_score_head"), 3, Act::Relu, false, d)?,
        })
    }

    /// `image` `[1, c, h, w]` (already with the dense prompt embedding added), `pe` its position
    /// encoding `[1, c, h, w]`, `sparse` the prompt tokens `[1, n, c]`, `high_res` the stride-4 and
    /// stride-8 features after `conv_s0` / `conv_s1`.
    pub fn forward(&self, image: Tensor<4>, pe: Tensor<4>, sparse: Tensor<3>, high_res: [Tensor<4>; 2]) -> Decoded {
        let [b, c, h, w] = image.dims();
        let out_tokens = Tensor::cat(vec![self.obj_score_token.clone(), self.iou_token.clone(), self.mask_tokens.clone()], 0).unsqueeze_dim::<3>(0);
        let tokens = Tensor::cat(vec![out_tokens, sparse], 1);
        // [b, hw, c]
        let mut keys = image.reshape([b, c, h * w]).swap_dims(1, 2);
        let key_pe = pe.reshape([b, c, h * w]).swap_dims(1, 2);
        let point_pe = tokens.clone();
        let mut queries = tokens;
        for blk in &self.blocks {
            queries = if blk.skip_first_pe {
                blk.self_attn.forward(queries.clone(), queries.clone(), queries)
            } else {
                let q = queries.clone() + point_pe.clone();
                let a = blk.self_attn.forward(q.clone(), q, queries.clone());
                queries + a
            };
            queries = blk.norm1.forward(queries);
            let q = queries.clone() + point_pe.clone();
            let k = keys.clone() + key_pe.clone();
            queries = blk.norm2.forward(queries + blk.t2i.forward(q, k, keys.clone()));
            queries = blk.norm3.forward(queries.clone() + blk.mlp.forward(queries));
            let q = queries.clone() + point_pe.clone();
            let k = keys.clone() + key_pe.clone();
            keys = blk.norm4.forward(keys + blk.i2t.forward(k, q, queries.clone()));
        }
        let q = queries.clone() + point_pe;
        let k = keys.clone() + key_pe;
        let queries = self.norm_final.forward(queries + self.final_t2i.forward(q, k, keys.clone()));
        let obj_out = queries.clone().narrow(1, 0, 1).squeeze_dim::<2>(1);
        let iou_out = queries.clone().narrow(1, 1, 1).squeeze_dim::<2>(1);
        let mask_tokens = queries.narrow(1, 2, 4);
        // upscale with the high-resolution features
        let src = keys.swap_dims(1, 2).reshape([b, c, h, w]);
        let [s0, s1] = high_res;
        let up = Act::Gelu.apply(self.up_ln.forward_2d(self.up1.forward(src) + s1));
        let up = Act::Gelu.apply(self.up2.forward(up) + s0);
        let [_, uc, uh, uw] = up.dims();
        let hyper: Vec<Tensor<2>> = (0..4).map(|i| self.hyper[i].forward(mask_tokens.clone().narrow(1, i, 1).squeeze_dim::<2>(1))).collect();
        let hyper = Tensor::stack::<3>(hyper, 1); // [b, 4, uc]
        let masks = hyper.matmul(up.reshape([b, uc, uh * uw])).reshape([b, 4, uh, uw]);
        Decoded { masks, iou: self.iou_head.forward(iou_out), mask_tokens, obj_score: self.obj_head.forward(obj_out) }
    }
}
