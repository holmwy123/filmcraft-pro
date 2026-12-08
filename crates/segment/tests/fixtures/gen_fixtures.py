"""Fixtures for filmcraft-segment: a small SAM 2.1 (same layers, tiny sizes) with random weights,
run through Meta's reference code, so the Rust port can be checked number for number."""
import sys, torch
from omegaconf import OmegaConf
from hydra.utils import instantiate
from safetensors.torch import save_file

out = sys.argv[1]
cfg = OmegaConf.load(sys.argv[2])  # sam2.1_hiera_t.yaml
m = cfg.model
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
torch.manual_seed(0)
model = instantiate(m, _recursive_=True).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight") or name.endswith(".gamma"):
            p.copy_(1.0 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))
weights = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
save_file(weights, f"{out}/sam2_small_random.safetensors")

io = {}
with torch.no_grad():
    img = torch.randn(1, 3, 256, 256)
    io["image"] = img
    bo = model.forward_image(img)
    _, feats, _, sizes = model._prepare_backbone_features(bo)
    feats[-1] = feats[-1] + model.no_mem_embed
    f = [x.permute(1, 2, 0).view(1, -1, *s) for x, s in zip(feats[::-1], sizes[::-1])][::-1]
    io["image_embed"], io["high_res_0"], io["high_res_1"] = f[-1], f[0], f[1]
    for i, x in enumerate(bo["backbone_fpn"]):
        io[f"fpn_{i}"] = x
    pts = torch.tensor([[[100.0, 80.0], [180.0, 200.0]]])
    lbl = torch.tensor([[1, 0]], dtype=torch.int32)
    io["points"], io["labels"] = pts, lbl.float()
    for multi in (True, False):
        r = model._forward_sam_heads(f[-1], {"point_coords": pts, "point_labels": lbl}, None, f[:-1], multi)
        tag = "multi" if multi else "single"
        io[f"{tag}_low_res"], io[f"{tag}_ious"], io[f"{tag}_obj_ptr"], io[f"{tag}_obj_score"] = r[0], r[2], r[5], r[6]
save_file({k: v.detach().clone().contiguous().float() for k, v in io.items()}, f"{out}/sam2_small_image_io.safetensors")
print({k: tuple(v.shape) for k, v in io.items()})
