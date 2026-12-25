# p14_gold.py — 原創 Apache-2.0 (xuan-xpu-port, 2026-12-23)。
# Torch gold (CPU, f32) for MiniMax-H3 video VAE encoder. Uses the vendor ComfyUI module
# READ-ONLY (import comfy.ldm.minimax.vae with the real comfy.ops.disable_weight_init so the
# single-frame autopad="causal_zero" path is the genuine vendor code). The vendor
# encode_temporal (line 829 z[:, :, :-self.token_drop], stop-based in CPython 3.12) is used
# UNMODIFIED as the gold; vendor_encode_temporal_fixed below is only an equivalence probe.
# Owner vendor/venv/model files are never modified.
#
# Usage (run with cwd=/home/imbelliz/h3-intel/vendor/ComfyUI so `comfy` imports):
#   p14_gold.py encode <out.npz> --t 17 --h 512 --w 768 --seed 1 [--tiling] [--mode video]
#   p14_gold.py layers <out.npz> --t 17 --h 512 --w 768 --seed 1
#   p14_gold.py bench  <out.json> --t 17 --h 512 --w 768 [--reps 2]
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

GOLD_CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"
FP32_CKPT = "/tmp/xuan-xpu-p34/data/vae_encoder_f32.safetensors"


def vendor_encode_temporal_fixed(self, x, device):
    """Vendor encode_temporal with the line-829 unary-minus bug fixed (stop-based slice)."""
    z_list = []
    for i in range(math.ceil(x.shape[2] / self.clip_length)):
        clip_x = x[:, :, i * self.clip_length:(i + 1) * self.clip_length, :, :].to(device)
        if clip_x.shape[2] < self.clip_length:
            pad_frames = clip_x[:, :, -1:].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
            clip_x = torch.cat([clip_x, pad_frames], dim=2)
        z_list.append(self._adaptive_encode(self._normalize_pixels(clip_x)))
    z = torch.cat(z_list, dim=2)
    if self.token_drop > 0:
        z = z[:, :, :z.shape[2] - self.token_drop]   # intended semantics
    return z


def build_encoder(ckpt=None, tiling=True):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    import comfy.ops as cops
    vae = MiniMaxH3VideoVAE(decoder=False, operations=cops.disable_weight_init, tiling=tiling).eval()
    from safetensors.torch import load_file
    sd = load_file(ckpt or GOLD_CKPT)
    sd = {k: v for k, v in sd.items() if not k.startswith("decoder.")}
    r = vae.load_state_dict(sd, strict=False)
    assert len(r.missing_keys) == 0, r.missing_keys[:8]
    vae.token_drop = 3
    vae.clip_length = 17
    vae.tokens_chunk_size = math.ceil(vae.clip_length / vae.vae_ratio_t)
    vae.tiling = tiling
    return vae


def synth_pixels(t, h, w, seed=1, mode="video"):
    """Deterministic pseudo-natural clip in [-1,1], [1,3,T,H,W] f32: smooth low-freq gradients +
    multi-frequency sines + noise + a hard-edge rectangle (exercises reflect pad and tile seams)."""
    g = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    tt = np.linspace(0, 1, t, dtype=np.float32)
    out = np.zeros((1, 3, t, h, w), dtype=np.float32)
    base = g.uniform(-1, 1, size=(3, 6)).astype(np.float32)
    for f in range(t):
        img = np.zeros((3, h, w), np.float32)
        for c in range(3):
            ph = base[c, 0] * 3 + tt[f] * 2.0 * (1 + (c == 1))
            img[c] += base[c, 1] * np.sin(3.1 * xx + ph) * np.cos(2.3 * yy + base[c, 2])
            img[c] += base[c, 3] * 0.5 * np.sin(11 * xx + 7 * yy + 5 * tt[f] + c)
            img[c] += base[c, 4] * 0.25 * np.cos(23 * xx - 17 * yy + base[c, 5])
        img = img + g.normal(0, 0.12, size=(3, h, w)).astype(np.float32)
        r0, r1 = int(h * 0.30 + 7 * tt[f]), int(h * 0.42 + 7 * tt[f])
        c0, c1 = int(w * 0.55), int(w * 0.70)
        img[:, r0:r1, c0:c1] = np.array([0.8, -0.4, 0.3], np.float32)[:, None, None]
        out[0, :, f] = img
    return np.clip(out, -1, 1)


def digest(a):
    a = np.asarray(a, dtype=np.float32)
    return dict(shape=list(a.shape), mean=float(a.mean()), std=float(a.std()), absmax=float(np.abs(a).max()),
                min=float(a.min()), max=float(a.max()), finite=bool(np.isfinite(a).all()),
                l2=float(np.linalg.norm(a)), first8=[float(x) for x in a.ravel()[:8]])


@torch.no_grad()
def run_encode(vae, x, want_layers=False, tiling=None):
    """x: np [1,3,T,H,W] in [-1,1]. Returns latent normed [1,24,Tl,Hl,Wl], mean half, layers."""
    xt = torch.from_numpy(np.ascontiguousarray(x)).float()
    if tiling is not None:
        vae.tiling = tiling
    layers, hooks = {}, []
    if want_layers:
        enc = vae.encoder
        def hk(nm):
            def f(m, i, o):
                layers[nm] = o.detach().float().numpy().copy()
            return f
        hooks.append(enc.conv_in.register_forward_hook(hk("conv_in")))
        for li, lv in enumerate(enc.down):
            for bi, blk in enumerate(lv.block):
                hooks.append(blk.register_forward_hook(hk(f"down.{li}.block.{bi}")))
                if hasattr(blk, "conv1"):
                    hooks.append(blk.norm1.register_forward_hook(hk(f"down.{li}.block.{bi}.norm1")))
                    hooks.append(blk.conv1.register_forward_hook(hk(f"down.{li}.block.{bi}.conv1")))
                    hooks.append(blk.norm2.register_forward_hook(hk(f"down.{li}.block.{bi}.norm2")))
                    hooks.append(blk.conv2.register_forward_hook(hk(f"down.{li}.block.{bi}.conv2")))
            if hasattr(lv, "downsample"):
                hooks.append(lv.downsample.register_forward_hook(hk(f"down.{li}.downsample")))
        hooks.append(enc.norm_out.register_forward_hook(hk("norm_out")))
        hooks.append(enc.conv_out.register_forward_hook(hk("conv_out")))
        hooks.append(vae.quant_conv.register_forward_hook(hk("quant_conv")))

    T = xt.shape[2]
    if T == 1:
        lat = vae._adaptive_encode(vae._normalize_pixels(xt))[:, :, -1:, :, :]
    else:
        from comfy.ldm.minimax import vae as _vmod
        lat = _vmod.MiniMaxH3VideoVAE.encode_temporal(vae, xt, "cpu")   # vendor original, unmodified
    mean = torch.chunk(lat.float(), 2, dim=1)[0]
    lm = vae.latents_mean.view(1, -1, 1, 1, 1).float()
    ls = vae.latents_std.view(1, -1, 1, 1, 1).float()
    normed = (mean - lm) / ls
    for h in hooks:
        h.remove()
    return dict(latent=normed.numpy(), mean=mean.numpy(), raw_moments=lat.numpy(), layers=layers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "bench", "layers", "vendor_check"])
    ap.add_argument("out")
    ap.add_argument("--t", type=int, default=17)
    ap.add_argument("--h", type=int, default=512)
    ap.add_argument("--w", type=int, default=768)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mode", default="video")
    ap.add_argument("--tiling", action="store_true")
    ap.add_argument("--no-tiling", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("P14_THREADS", "20")))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tiling = not a.no_tiling
    vae = build_encoder(tiling=tiling)
    x = synth_pixels(a.t, a.h, a.w, a.seed, a.mode)
    if a.cmd == "encode":
        t0 = time.time(); r = run_encode(vae, x); dt = time.time() - t0
        np.savez(a.out, latent=r["latent"], raw_moments=r["raw_moments"], x=x, time_s=dt)
        print(json.dumps(dict(latent=digest(r["latent"]), time_s=dt)))
    elif a.cmd == "layers":
        r = run_encode(vae, x, want_layers=True)
        np.savez(a.out, **r["layers"])
        print(json.dumps({k: digest(v) for k, v in r["layers"].items()}))
    elif a.cmd == "vendor_check":
        xt = torch.from_numpy(np.ascontiguousarray(x)).float()
        from comfy.ldm.minimax import vae as vmod
        z0 = vmod.MiniMaxH3VideoVAE.encode_temporal(vae, xt, "cpu")
        z1 = vendor_encode_temporal_fixed(vae, xt, "cpu")
        print(json.dumps(dict(vendor_original=list(z0.shape), stop_based=list(z1.shape),
                              max_abs_diff=float((z0 - z1).abs().max()))))
    elif a.cmd == "bench":
        ts = []
        for _ in range(a.reps):
            t0 = time.time(); run_encode(vae, x); ts.append(time.time() - t0)
        json.dump(dict(sec=ts, t=a.t, h=a.h, w=a.w, threads=a.threads, tiling=tiling), open(a.out, "w"))
        print(json.dumps(dict(sec=ts, t=a.t, h=a.h, w=a.w)))
