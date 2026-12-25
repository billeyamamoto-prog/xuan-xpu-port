# p15_gold_video.py — torch/ComfyUI gold for the video VAE decoder (vendor read-only).
# Usage (run from the ComfyUI checkout with PYTHONPATH=.):
#   python p15_gold_video.py tile --z z.bin --out rgb.npy [--finalize]
#       decodes one tile (no tiling): post_quant_conv + ViT3D decoder, raw (pre-Imagenet)
#       or finalized [0,1] pixels.
#   python p15_gold_video.py decode --z z.bin --out rgb.npy
#       full vendor MiniMaxH3VideoVAE.decode (tiling + temporal chunking + finalize)
#   python p15_gold_video.py synth --t T --h H --w W --out z.bin [--seed 1] [--scale 1]
#   python p15_gold_video.py stats --rgb rgb.npy
import argparse, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from p15_common import read_bin, write_bin

CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"

def load_video_vae(device="cpu"):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    from comfy import ops as comfy_ops
    from safetensors.torch import load_file
    sd = load_file(CKPT)
    # keep only decoder tensors (the checkpoint also has the encoder; we don't need it)
    sd = {k: v for k, v in sd.items() if not k.startswith("encoder.") and not k.startswith("quant_conv.")}
    m = MiniMaxH3VideoVAE(operations=comfy_ops.disable_weight_init, num_layers=36)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    m.eval()
    return m.to(device)

def tile_decode(m, z, finalize=False, device="cpu"):
    # z is the normalized latent [1,24,t,h,w]; denormalize like MiniMaxH3VideoVAE.decode
    # (z*latents_std + latents_mean), then post_quant_conv -> decoder (ViT3D).
    zz = z * m.latents_std.view(1, -1, 1, 1, 1).to(z) + m.latents_mean.view(1, -1, 1, 1, 1).to(z)
    with torch.no_grad():
        h = m.decoder(m.post_quant_conv(zz))
    if finalize:
        return m._finalize_pixels(h)
    return h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tile", "decode", "synth", "stats"])
    ap.add_argument("--z"); ap.add_argument("--out"); ap.add_argument("--rgb")
    ap.add_argument("--t", type=int, default=1); ap.add_argument("--h", type=int, default=4); ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.cmd == "synth":
        g = torch.Generator().manual_seed(a.seed)
        z = torch.randn((1, 24, a.t, a.h, a.w), generator=g) * a.scale
        write_bin(a.out, z.numpy()); print("wrote", a.out, z.shape); return
    if a.cmd == "stats":
        x = read_bin(a.rgb)
        print("shape", x.shape, "finite", bool(np.isfinite(x).all()), "min", float(x.min()), "max", float(x.max()), "mean", float(x.mean()), "std", float(x.std()))
        return
    m = load_video_vae(a.device)
    z = torch.from_numpy(read_bin(a.z)).to(a.device)
    if a.cmd == "tile":
        y = tile_decode(m, z, finalize=a.finalize, device=a.device)
        write_bin(a.out, y.cpu().numpy())
        y = y.cpu().numpy()
        print("gold tile:", y.shape, "finite", bool(np.isfinite(y).all()), "min %.4f max %.4f mean %.4f" % (y.min(), y.max(), y.mean()))
    else:
        with torch.no_grad():
            y = m.decode(z)
        write_bin(a.out, y.cpu().numpy())
        y = y.cpu().numpy()
        print("gold decode:", y.shape, "finite", bool(np.isfinite(y).all()), "min %.4f max %.4f mean %.4f" % (y.min(), y.max(), y.mean()))
if __name__ == "__main__":
    main()
