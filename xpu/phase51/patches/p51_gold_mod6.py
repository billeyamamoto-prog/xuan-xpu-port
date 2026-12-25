#!/usr/bin/env python3
"""Phase 51: gold adaln tables for blocks 0/20/49 via the guider path (same as p50_goldk.py):
hook adaln_proj.forward hook -> [M*3, 6*hidden] view/chunk -> tables [3, hidden] per chunk."""
import sys, io, zipfile, numpy as np, torch
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
torch.set_grad_enabled(False)
import comfy.sd, comfy.samplers, comfy.nested_tensor
from comfy_extras.nodes_custom_sampler import Guider_Basic
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
g = "/tmp/xuan-xpu-p49_out/gold_t2va/"
xv = torch.from_numpy(np.load(g + "init_video.npy")); xa = torch.from_numpy(np.load(g + "init_audio.npy"))
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz"); hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(-1, 5120).astype(np.float32)
S = 7; cond = torch.from_numpy(hid).unsqueeze(0); tags = torch.ones(S, dtype=torch.int64)
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
dm = mp.model.diffusion_model
seen = {}
LAYERS = (0, 20, 49)
for L in LAYERS:
    blk = dm.blocks[L]
    def hk_mod(m, a, o, L=L):
        seen[L] = [t.detach().float().cpu().numpy() for t in o]
    blk.adaln_proj.register_forward_hook(hk_mod)
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
out = {}
for L in LAYERS:
    print("L", L, [t.shape for t in seen[L]], "means", [np.round(t.mean(axis=1), 4).tolist() for t in seen[L]][:2])
    for c in range(6):
        out[f"L{L}_c{c}"] = seen[L][c]
np.savez("/tmp/xuan-xpu-p51_tmp/gold_blocks_adaln.npz", **out)
print("saved")
