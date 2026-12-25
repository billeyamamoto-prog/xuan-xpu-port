#!/usr/bin/env python3
"""Phase 51: owner gold intermediates for the tiny T2VA shape (hooks only,
read-only vendor).  Extends the Phase 49 dump (in_blk / after_blk) with
per-layer audio-row detail: for blocks 0,1,10,20,30,40,49 save
  - after_blk  [S,5376]
  - attn_in   (block input to attention: prologue+norm1+mod, pre-attn)
  - attn_out  (attention module output)
  - mlp_out   (mlp module output)
  - norm1
Re-run from the same latent/tags/conditioning as /tmp/p49tmp/p49_gold_layers.py.
"""
import io, os, sys, zipfile
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
import numpy as np, torch
torch.set_grad_enabled(False)
import comfy.sd

CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
OUT = "/tmp/xuan-xpu-p51_tmp/golddump_rerun"
os.makedirs(OUT, exist_ok=True)
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz")
hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(7, 5120).astype(np.float32)
S, latent_t, lat_h, lat_w, audio_t = 7, 5, 4, 4, 5
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
model = mp.model; dm = model.diffusion_model
cond = torch.from_numpy(hid).unsqueeze(0)
tags = torch.ones(S, dtype=torch.int64)
x_v = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_video.npy")
x_a = np.load("/tmp/xuan-xpu-p49_out/gold_t2va/init_audio.npy")
latent_shapes = [(1, 24, latent_t, lat_h, lat_w), (1, 32, 2, audio_t)]
x = torch.from_numpy(np.concatenate([x_v.reshape(-1), x_a.reshape(-1)]).reshape(1, 1, -1).astype(np.float32))
noise_shape = x.shape
ec = model.extra_conds(cross_attn=cond, device=torch.device("cpu"), noise=torch.zeros(noise_shape),
                       latent_shapes=latent_shapes, minimax_token_tags=tags)
payload = ec["minimax_payload"].cond
print("payload audio_scale", payload.get("audio_scale"), "tags", tuple(payload["text_token_tags"].shape))
kept = {}


def save(name, t):
    t = t.detach().float().cpu()
    kept[name] = tuple(t.shape)
    np.save(os.path.join(OUT, name + ".npy"), t.numpy())


dm._embed_and_pack_orig = dm._embed_and_pack


def hook_embed(*a, **k):
    h = dm._embed_and_pack_orig(*a, **k)
    save("xp_gold_packed_h", h)
    return h


dm._embed_and_pack = hook_embed
LAYERS = (0, 1, 10, 20, 30, 40, 49)
for i, blk in enumerate(dm.blocks):
    if i not in LAYERS:
        continue

    def pre(m, a, k, i=i):
        img = k["img"] if (isinstance(k, dict) and "img" in k) else (a[0] if a else None)
        save(f"xp_gold_in_blk{i}", img)

    def post(m, a, k, out, i=i):
        save(f"xp_gold_after_blk{i}", out)

    blk.register_forward_pre_hook(pre, with_kwargs=True)
    blk.register_forward_hook(post, with_kwargs=True)
    blk.norm1.register_forward_hook(lambda m, a, o, i=i: save(f"xp_gold_l{i}_norm1", o))
    def attn_pre(m, a, k, i=i):
        xx = k.get("x") if isinstance(k, dict) else None
        if xx is None:
            xx = a[0] if a else None
        save(f"xp_gold_l{i}_attn_in", xx)
    blk.attn.register_forward_pre_hook(attn_pre, with_kwargs=True)
    blk.attn.register_forward_hook(lambda m, a, o, i=i: save(f"xp_gold_l{i}_attn_out", o))
    blk.mlp.register_forward_hook(lambda m, a, o, i=i: save(f"xp_gold_l{i}_mlp_out", o))

dm.token_refiner.register_forward_hook(lambda m, a, o: save("xp_gold_text_emb", o))


def final_hook(m, a, o):
    print("final out type", type(o), [(type(t), tuple(t.shape) if hasattr(t, "shape") else None)
                                      for t in (o if isinstance(o, (tuple, list)) else [o])], flush=True)
    save("xp_gold_final_v", o[0]); save("xp_gold_final_a", o[1])


dm.final_layer.register_forward_hook(final_hook)
out = model._apply_model(x, torch.tensor([1.0]), c_crossattn=ec["c_crossattn"].cond,
                         **{k: v.cond for k, v in ec.items() if k not in ("c_crossattn", "minimax_payload")},
                         minimax_payload=payload)
save("xp_gold_model_out", out)
np.save(os.path.join(OUT, "xp_gold_x.npy"), x.numpy())
print("done", kept)
