#!/usr/bin/env python3
"""Phase 51: same-path gold per-layer states (the _apply_model path == golddump path) for
layers 8..24 to locate where the audio rows start to diverge.  Writes
/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_after_blk{L}.npy for L in 8..24."""
import sys, io, zipfile, numpy as np, torch
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
torch.set_grad_enabled(False)
import comfy.sd
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
OUT = "/tmp/xuan-xpu-p51_tmp/golddump2"
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz")
hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(7, 5120).astype(np.float32)
S, latent_t, lat_h, lat_w, audio_t = 7, 5, 4, 4, 5
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
model = mp.model; dm = model.diffusion_model
cond = torch.from_numpy(hid).unsqueeze(0); tags = torch.ones(S, dtype=torch.int64)
x_v = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_video.npy")
x_a = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_audio.npy")
latent_shapes = [(1, 24, latent_t, lat_h, lat_w), (1, 32, 2, audio_t)]
x = torch.from_numpy(np.concatenate([x_v.reshape(-1), x_a.reshape(-1)]).reshape(1, 1, -1).astype(np.float32))
ec = model.extra_conds(cross_attn=cond, device=torch.device("cpu"), noise=torch.zeros(x.shape),
                       latent_shapes=latent_shapes, minimax_token_tags=tags)
payload = ec["minimax_payload"].cond
LAYERS = list(range(8, 25))
for i, blk in enumerate(dm.blocks):
    if i not in LAYERS:
        continue
    blk.register_forward_pre_hook(lambda m, a, i=i: np.save(f"{OUT}/p51_gold_in_blk{i}.npy", a[0].detach().float().cpu().numpy()))
    blk.register_forward_hook(lambda m, a, o, i=i: np.save(f"{OUT}/p51_gold_after_blk{i}.npy", o.detach().float().cpu().numpy()))
out = model._apply_model(x, torch.tensor([1.0]), c_crossattn=ec["c_crossattn"].cond,
                         **{k: v.cond for k, v in ec.items() if k not in ("c_crossattn", "minimax_payload")},
                         minimax_payload=payload)
print("done")
