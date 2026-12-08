"""Video tracking fixture: the same small random SAM 2.1 as gen_fixtures.py, run through Meta's
SAM2VideoPredictor (with the video predictor's settings) on four synthetic frames."""
import os, sys, tempfile, torch, numpy as np
from PIL import Image
from omegaconf import OmegaConf
from hydra.utils import instantiate
from safetensors.torch import save_file, load_file

out, cfg_path = sys.argv[1], sys.argv[2]
cfg = OmegaConf.load(cfg_path)
m = cfg.model
m._target_ = "sam2.sam2_video_predictor.SAM2VideoPredictor"
m.image_size = 256
t = m.image_encoder.trunk
t.embed_dim, t.num_heads, t.stages, t.global_att_blocks = 16, 1, [1, 2, 2, 1], [4]
n = m.image_encoder.neck
n.d_model, n.backbone_channel_list = 32, [128, 64, 32, 16]
n.position_encoding.num_pos_feats = 32
ma = m.memory_attention
ma.d_model, ma.num_layers = 32, 2
ma.layer.d_model, ma.layer.dim_feedforward = 32, 64
for a in (ma.layer.self_attention, ma.layer.cross_attention):
    a.embedding_dim, a.feat_sizes = 32, [16, 16]
ma.layer.cross_attention.kv_in_dim = 16
me = m.memory_encoder
me.out_dim, me.in_dim = 16, 32
me.position_encoding.num_pos_feats = 16
me.mask_downsampler.embed_dim = 32
me.fuser.layer.dim = 32
# the video predictor's settings (build_sam2_video_predictor), holes left unfilled
m.sam_mask_decoder_extra_args = {"dynamic_multimask_via_stability": True, "dynamic_multimask_stability_delta": 0.05, "dynamic_multimask_stability_thresh": 0.98}
m.binarize_mask_from_pts_for_mem_enc = True
m.fill_hole_area = 0
model = instantiate(m, _recursive_=True).eval()
model.load_state_dict(load_file(f"{out}/sam2_small_random.safetensors"))

rng = np.random.default_rng(1)
d = tempfile.mkdtemp()
for i in range(5):
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(small).resize((256, 256), Image.BILINEAR).save(f"{d}/{i}.jpg", quality=95)
io = {}
with torch.inference_mode():
    st = model.init_state(d)
    io["frames"] = st["images"].float()
    _, _, m1 = model.add_new_points_or_box(st, frame_idx=2, obj_id=1, points=[[120.0, 100.0]], labels=[1])
    io["click_mask"] = st["output_dict_per_obj"][0]["cond_frame_outputs"].get(2, st["temp_output_dict_per_obj"][0]["cond_frame_outputs"].get(2))["pred_masks"]
    # a second click on the same frame refines it
    model.add_new_points_or_box(st, frame_idx=2, obj_id=1, points=[[60.0, 200.0]], labels=[0], clear_old_points=False)
    io["refined_mask"] = st["temp_output_dict_per_obj"][0]["cond_frame_outputs"][2]["pred_masks"]
    for f, _, _ in model.propagate_in_video(st):
        o = st["output_dict_per_obj"][0]
        r = o["cond_frame_outputs"].get(f) or o["non_cond_frame_outputs"].get(f)
        io[f"fwd_{f}"] = r["pred_masks"]
        io[f"fwd_{f}_score"] = r["object_score_logits"]
    for f, _, _ in model.propagate_in_video(st, reverse=True):
        o = st["output_dict_per_obj"][0]
        r = o["cond_frame_outputs"].get(f) or o["non_cond_frame_outputs"].get(f)
        io[f"rev_{f}"] = r["pred_masks"]
save_file({k: v.detach().clone().contiguous().float() for k, v in io.items()}, f"{out}/sam2_small_video_io.safetensors")
print({k: tuple(v.shape) for k, v in io.items()})
