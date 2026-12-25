#!/usr/bin/env python3
"""Phase 51: isolated gold block probe.  For each layer L in 0,1,... run gold
block L alone on gold in_blk{L} (hook arguments) and dump intermediate stats
(norm1/attn/mlp/out per region).  Uses the real guider path (hooks capture
the block inputs) so all arguments (t_emb, mod_segments, rope) are genuine."""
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
LAYERS = set(range(0, 50))
stats = {}
args_seen = {}

def mk_pre(L):
    def pre(m, a, k):
        img = k["img"] if isinstance(k, dict) and "img" in k else (a[0] if a else None)
        args_seen[L] = dict(img=img.detach().clone(), t_emb=k.get("t_emb"), mod_segments=k.get("mod_segments"),
                            rope_freqs=k.get("rope_freqs"))
    return pre

def mk_post(L):
    def post(m, a, k, out, L=L):
        stats[L] = out.detach().float().cpu().numpy()
    return post

for L in (0, 1, 10, 20, 30, 40, 49):
    blk = dm.blocks[L]
    blk.register_forward_pre_hook(mk_pre(L), with_kwargs=True)
    blk.register_forward_hook(mk_post(L), with_kwargs=True)

# intermediate capture for layer 0: norm1/attn/mlp
z0 = {}
blk = dm.blocks[0]
blk.norm1.register_forward_hook(lambda m, a, o: z0.__setitem__("norm1", o.detach().float().cpu().numpy()))
blk.attn.register_forward_hook(lambda m, a, o: z0.__setitem__("attn", o.detach().float().cpu().numpy()))
blk.mlp.register_forward_hook(lambda m, a, o: z0.__setitem__("mlp", o.detach().float().cpu().numpy()))

guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
OUT = "/tmp/xuan-xpu-p51_tmp/iso/"
import os; os.makedirs(OUT, exist_ok=True)
for L in (0, 1, 10, 20, 30, 40, 49):
    np.save(OUT + f"gold_out_blk{L}.npy", stats[L])
for k, v in z0.items():
    np.save(OUT + f"gold_l0_{k}.npy", v)
# save args for layer 0 and 20 for isolated re-runs
for L in (0, 20, 49):
    a = args_seen[L]
    np.save(OUT + f"args_L{L}_img.npy", a["img"].float().cpu().numpy())
    te = a["t_emb"]
    np.save(OUT + f"args_L{L}_temb.npy", te.detach().float().cpu().numpy() if hasattr(te, "detach") else np.asarray(te))
    print("L", L, "mod_segments", a["mod_segments"], "t_emb shape", None if te is None else tuple(te.shape),
          "img", tuple(a["img"].shape), a["img"].dtype)
A = slice(7, 17); V = slice(17, 37)
for nm, a in z0.items():
    a = a.astype(np.float64)
    print(nm, "rms all %.4g audio %.4g video %.4g audio max %.4g video max %.4g" % (np.sqrt((a**2).mean()), np.sqrt((a[A]**2).mean()), np.sqrt((a[V]**2).mean()), np.abs(a[A]).max(), np.abs(a[V]).max()))
for L in (0, 1, 10, 20, 30, 40, 49):
    a = stats[L].astype(np.float64)
    print("out L", L, "rms all %.4g audio %.4g video %.4g audio max %.4g" % (np.sqrt((a**2).mean()), np.sqrt((a[A]**2).mean()), np.sqrt((a[V]**2).mean()), np.abs(a[A]).max()))
