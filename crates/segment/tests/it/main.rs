//! The port against Meta's reference: a small SAM 2.1 with random weights, run through the
//! reference code by `tests/fixtures/gen_fixtures.py`, must give the same numbers here.

use burn::tensor::{Device, Tensor, TensorData};
use filmcraft_segment::{Config, Point, Sam2, Weights};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn small() -> (Sam2, Weights, Device) {
    let d = Device::flex();
    let ws = Weights::from_safetensors(&fixture("sam2_small_random.safetensors")).unwrap();
    let mut cfg = Config::tiny();
    cfg.trunk.embed_dim = 16;
    cfg.trunk.stages = vec![1, 2, 2, 1];
    cfg.trunk.global_att_blocks = vec![4];
    cfg.image_size = 256;
    let io = Weights::from_safetensors(&fixture("sam2_small_image_io.safetensors")).unwrap();
    (Sam2::load(&ws, cfg, &d).unwrap(), io, d)
}

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

/// Largest difference relative to the reference's largest magnitude.
fn close(name: &str, got: Vec<f32>, want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff / scale < tol, "{name}: max diff {diff} (scale {scale})");
}

fn want(io: &Weights, name: &str) -> Vec<f32> {
    io.raw_values(name).unwrap().to_vec()
}

#[test]
fn image_features_match_the_reference() {
    let (sam, io, d) = small();
    let (shape, img) = io.raw_shape_values("image").unwrap();
    let image = Tensor::<4>::from_data(TensorData::new(img.to_vec(), shape.clone()), &d);
    let emb = sam.encode_tensor(image);
    close("high_res_0", values(emb.high_res[0].clone()), &want(&io, "high_res_0"), 1e-4);
    close("high_res_1", values(emb.high_res[1].clone()), &want(&io, "high_res_1"), 1e-4);
    close("image_embed", values(emb.image.clone()), &want(&io, "image_embed"), 1e-4);
}

#[test]
fn clicks_give_the_reference_masks() {
    let (mut sam, io, d) = small();
    // (this fixture comes from the model without the predictors' unstable-mask fallback)
    sam.dynamic_multimask = false;
    let (shape, img) = io.raw_shape_values("image").unwrap();
    let emb = sam.encode_tensor(Tensor::<4>::from_data(TensorData::new(img.to_vec(), shape.clone()), &d));
    let pts = want(&io, "points");
    let lbl = want(&io, "labels");
    let points: Vec<Point> = (0..lbl.len()).map(|i| Point { x: pts[i * 2], y: pts[i * 2 + 1], add: lbl[i] > 0.5 }).collect();
    for (tag, multi) in [("multi", true), ("single", false)] {
        let p = sam.predict(&emb, &points, None, multi);
        close(&format!("{tag}_low_res"), values(p.masks), &want(&io, &format!("{tag}_low_res")), 1e-3);
        close(&format!("{tag}_ious"), values(p.iou), &want(&io, &format!("{tag}_ious")), 1e-3);
        close(&format!("{tag}_obj_score"), values(p.obj_score), &want(&io, &format!("{tag}_obj_score")), 1e-3);
        close(&format!("{tag}_obj_ptr"), values(p.obj_ptr), &want(&io, &format!("{tag}_obj_ptr")), 1e-3);
    }
}

#[test]
fn tracking_through_a_clip_matches_the_reference() {
    use filmcraft_segment::{Embedding, Tracker};
    let (sam, _, d) = small();
    let io = Weights::from_safetensors(&fixture("sam2_small_video_io.safetensors")).unwrap();
    let (shape, frames) = io.raw_shape_values("frames").unwrap();
    let n = shape[0];
    let per = frames.len() / n;
    let embs: Vec<Embedding> =
        (0..n).map(|i| sam.encode_tensor(Tensor::<4>::from_data(TensorData::new(frames[i * per..(i + 1) * per].to_vec(), [1, 3, 256, 256]), &d))).collect();
    let mut embed = |f: usize| embs.get(f).cloned();
    let mut t = Tracker::new(n);
    let c = t.click(&sam, 2, &embs[2], &[Point { x: 120.0, y: 100.0, add: true }], true);
    close("click", values(c.masks), &want(&io, "click_mask"), 1e-3);
    let c = t.click(&sam, 2, &embs[2], &[Point { x: 60.0, y: 200.0, add: false }], false);
    close("refined", values(c.masks), &want(&io, "refined_mask"), 1e-3);
    for f in 2..n {
        let r = t.track(&sam, f, &mut embed, false).unwrap();
        // memories are kept in bfloat16, as in the reference: a little looser
        close(&format!("fwd_{f}"), values(r.masks), &want(&io, &format!("fwd_{f}")), 1e-2);
    }
    for f in (0..=2).rev() {
        let r = t.track(&sam, f, &mut embed, true).unwrap();
        close(&format!("rev_{f}"), values(r.masks), &want(&io, &format!("rev_{f}")), 1e-2);
    }
}

/// The released checkpoints are PyTorch files: tensors saved by `torch.save` (a few of the fixture
/// weights, under `model` as in the releases) load the same as from safetensors.
#[test]
fn pytorch_checkpoints_load() {
    let p = std::path::PathBuf::from(format!("{}/tests/fixtures/sam2_small_subset.pt", env!("CARGO_MANIFEST_DIR")));
    let pt = Weights::from_pytorch_file(&p).unwrap();
    let st = Weights::from_safetensors(&fixture("sam2_small_random.safetensors")).unwrap();
    for k in ["no_mem_embed", "sam_mask_decoder.iou_token.weight", "image_encoder.trunk.blocks.3.attn.qkv.weight"] {
        assert_eq!(pt.raw_shape_values(k).unwrap(), st.raw_shape_values(k).unwrap(), "{k}");
    }
}
