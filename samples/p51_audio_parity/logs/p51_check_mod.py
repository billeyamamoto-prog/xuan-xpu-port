#!/usr/bin/env python3
"""Phase 51: verify mod6 tables vs gold adaln_proj outputs (all tags, first layer) + per-tag stats."""
import sys, numpy as np, torch
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
torch.set_grad_enabled(False)
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
# p50 gold tables: p50_goldk_mod*.npy are the guider's gold tables (shape [3,5376] each)
G = "/home/imbelliz/h3-intel/../../orca/workspaces/xuan-xpu/xuan-xpu-port/samples/p50_dit_prologue/results_gold"
import os
try:
    print("gold mod files:", sorted(os.listdir(G))[:12])
except Exception as e:
    print("no gold dir", e)
# compare with p51 gold hook: dump adaln outputs for block 0 and 49 from the guider path
import comfy.sd, zipfile, io
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz")
hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(7, 5120).astype(np.float32)
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16}); model = mp.model; dm = model.diffusion_model
cond = torch.from_numpy(hid).unsqueeze(0); tags = torch.ones(7, dtype=torch.int64)
x_v = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_video.npy"); x_a = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_audio.npy")
x = torch.from_numpy(np.concatenate([x_v.reshape(-1), x_a.reshape(-1)]).reshape(1, 1, -1).astype(np.float32))
ec = model.extra_conds(cross_attn=cond, device=torch.device("cpu"), noise=torch.zeros(x.shape), latent_shapes=[(1, 24, 5, 4, 4), (1, 32, 2, 5)], minimax_token_tags=tags)
payload = ec["minimax_payload"].cond
resc = {}
for L in (0, 20, 49):
    blk = dm.blocks[L]
    def hook(m, a, o, L=L):
        resc[L] = [t.detach().float().cpu().numpy() for t in o]
    blk.adaln_proj.register_forward_hook(hook)
out = model._apply_model(x, torch.tensor([1.0]), c_crossattn=ec["c_crossattn"].cond,
                         **{k: v.cond for k, v in ec.items() if k not in ("c_crossattn", "minimax_payload")}, minimax_payload=payload)
np.savez("/tmp/xuan-xpu-p51_tmp/gold_blocks_adaln.npz", **{f"L{L}_c{i}": resc[L][i] for L in resc for i in range(6)})
for L in resc:
    print("L", L, [ (resc[L][i].shape, float(resc[L][i][:, :].mean())) for i in range(6)])
    for i in range(6):
        a = resc[L][i]
        print("   chunk", i, "rows(tag) means", np.round(a.mean(axis=1), 4).tolist(), "rms", np.round(np.sqrt((a**2).mean(axis=1)), 4).tolist())
