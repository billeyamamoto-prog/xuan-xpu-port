# p15_gold_audio.py — torch/ComfyUI gold for the audio VAE (MiniMaxH3AudioVAE, vendor read-only).
# Usage (from the ComfyUI checkout, PYTHONPATH=.):
#   python p15_gold_audio.py decode --latents z.npy --out wav.npy [--layout comfy|xuan]
#   python p15_gold_audio.py encode --wave wav.npy --out z.npy
#   python p15_gold_audio.py synth-latents --t 130 --out z.npy [--seed 1] [--layout comfy]
#   python p15_gold_audio.py dump --latents z.npy --out layer.npz  (per-stage hooks for debugging)
import argparse, json, math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from p15_common import read_bin, write_bin

CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"

def load_audio_vae(ckpt=CKPT, device="cpu"):
    from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
    from safetensors.torch import load_file
    sd = load_file(ckpt)
    m = MiniMaxH3AudioVAE()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing: raise SystemExit("missing keys: %s" % missing[:5])
    m.eval()
    return m.to(device)

def synth_latents(t, seed=1, layout="comfy", scale=1.0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((1, 32, 2, t), generator=g, dtype=torch.float32) * scale
    return z.numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decode", "encode", "synth-latents", "dump"])
    ap.add_argument("--latents"); ap.add_argument("--wave"); ap.add_argument("--out")
    ap.add_argument("--t", type=int, default=130); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layout", default="comfy")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.cmd == "synth-latents":
        write_bin(a.out, synth_latents(a.t, a.seed, a.layout))
        print("wrote", a.out); return
    m = load_audio_vae(device=a.device)
    if a.cmd == "decode":
        z = torch.from_numpy(read_bin(a.latents)).to(a.device)
        # xuan layout [B,S,C,T] -> comfy [B,C,S,T]
        if a.layout == "xuan":
            z = z.permute(0, 2, 1, 3).contiguous()
        with torch.no_grad():
            w = m.decode(z)
        out = w.cpu().numpy()
        write_bin(a.out, out)
        fin = np.isfinite(out).all()
        print("gold audio decode:", out.shape, "finite", fin, "min %.4f max %.4f absmax %.4f" % (out.min(), out.max(), np.abs(out).max()))
    elif a.cmd == "encode":
        x = torch.from_numpy(read_bin(a.wave)).to(a.device)
        with torch.no_grad():
            z = m.encode(x)
        out = z.cpu().numpy()
        write_bin(a.out, out)
        print("gold audio encode:", out.shape, "finite", np.isfinite(out).all())
    elif a.cmd == "dump":
        z = torch.from_numpy(read_bin(a.latents))
        if a.layout == "xuan":
            z = z.permute(0, 2, 1, 3).contiguous()
        hooks = {}
        with torch.no_grad():
            b, c, s, t = z.shape
            zz = z.permute(0, 2, 1, 3).reshape(b * s, c, t)
            zz = zz * m.latents_std.view(1, -1, 1) + m.latents_mean.view(1, -1, 1)
            x = m.dec_in_proj(zz); hooks["dec_in_proj"] = x.clone()
            x = m.decoder.conv_pre(x); hooks["conv_pre"] = x.clone()
            for i in range(m.decoder.num_upsamples):
                x = m.decoder.ups[i][0](x); hooks["ups.%d" % i] = x.clone()
                xs = None
                for j in range(m.decoder.num_kernels):
                    r = m.decoder.resblocks[i * m.decoder.num_kernels + j](x)
                    xs = r if xs is None else xs + r
                x = xs / m.decoder.num_kernels; hooks["stage.%d" % i] = x.clone()
            x = m.decoder.activation_post(x); hooks["act_post"] = x.clone()
            x = m.decoder.conv_post(x).clamp(-1, 1); hooks["conv_post"] = x.clone()
        np.savez(a.out, **{k: v.cpu().numpy() for k, v in hooks.items()})
        print("dumped", list(hooks))
if __name__ == "__main__":
    main()
