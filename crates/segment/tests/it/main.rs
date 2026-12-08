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
    let (sam, io, d) = small();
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
