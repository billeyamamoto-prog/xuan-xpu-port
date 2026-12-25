#!/usr/bin/env python3
"""Phase-13d: recover the effective patch-proj input rows from gold's packed
ref_img rows (least-squares against the bf16 patch-proj weight) and compare
with our recipe (0.999*patchify(latent) + 0.001*randn(seed)) to find the 2e-3
difference in the reference rows."""
import sys

import numpy as np
import torch

G = "/tmp/xuan-xpu-p13d/work/gold_all/"
REFS = "/tmp/xuan-xpu-p13d/work/samples/p9_ref2va/refs/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
sys.path.insert(0, "/tmp/xuan-xpu-p13d/work/xpu/phase13")
from p13_run_helpers import patchify_video  # noqa: E402


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    gold = rb(G + "packed_h.bf16", (11221, 5376))
    refs = torch.load(REFS + "ref_blocks.pt", map_location="cpu", weights_only=False)
    for i, r in enumerate(refs):
        print("ref", i, {k: (tuple(v.shape), v.dtype) if torch.is_tensor(v) else v for k, v in r.items() if k not in ("latent", "audio_latent")})
        for k in ("latent", "audio_latent"):
            if k in r and torch.is_tensor(r[k]):
                print("   ", k, tuple(r[k].shape), r[k].dtype, "min/max", float(r[k].min()), float(r[k].max()))
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        vw = f.get_tensor("video_patch_proj.weight").to(torch.bfloat16).float()
        vb = f.get_tensor("video_patch_proj.bias").to(torch.bfloat16).float()
        aw = f.get_tensor("audio_patch_proj.weight").to(torch.bfloat16).float()
        ab = f.get_tensor("audio_patch_proj.bias").to(torch.bfloat16).float()
    # ref_img1 rows = gold[1231:1615] (384)
    vid_parts, vrs = [], []
    for r in refs:
        if r.get("latent") is not None:
            rr = patchify_video(r["latent"]).float()
            g = torch.Generator("cpu").manual_seed(1)
            noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
            vid_parts.append(0.999 * rr + 0.001 * noise)
            vrs.append(rr)
    r_rec = torch.cat([0.999 * v + 0.001 * torch.randn(v.shape, generator=torch.Generator("cpu").manual_seed(1), dtype=torch.float32) for v in vrs], dim=0)
    g_img = torch.cat([gold[1231:1615], gold[1745:6353]], dim=0)  # [4992, 5376]
    # solve r_eff: g_img ~ r @ vw.T + vb  =>  vw @ r^T = (g_img - vb)^T
    y = (g_img - vb).T   # [5376, 4992]
    A = vw               # [5376, 96]
    sol = torch.linalg.lstsq(A, y).solution   # [96, 4992]
    r_eff = sol.T         # [4992, 96]
    print("residual of lstsq fit:", rel(A @ sol + vb[:, None], g_img.T))
    print("recovered r_eff vs our recipe r: rel %.4e" % rel(r_eff, r_rec))
    print("recovered r_eff vs plain patchify rr: rel %.4e" % rel(r_eff, torch.cat(vrs, dim=0)))
    # how big is the noise term?
    print("noise term rms %.4e  rr rms %.4f" % (float((r_rec - torch.cat(vrs, 0)).pow(2).mean().sqrt()), float(torch.cat(vrs, 0).pow(2).mean().sqrt())))
    # correlate (r_eff - rr) with noise to see whether the noise scale is the same
    n = r_rec - torch.cat(vrs, 0)
    d = r_eff - torch.cat(vrs, 0)
    print("corr(d, noise): %.4f  |d|/|noise| %.4f" % (float((d * n).sum() / (d.norm() * n.norm())), float(d.norm() / n.norm())))
    # SNR/scale per row
    print("r_eff vs rr per-row rel (median) %.4e" % float(((r_eff - torch.cat(vrs, 0)).norm(dim=1) / torch.cat(vrs, 0).norm(dim=1)).median()))
    # check ratio r_eff/rr
    ratio = (r_eff * torch.cat(vrs, 0)).sum(1) / torch.cat(vrs, 0).pow(2).sum(1)
    print("scale ratio quantiles:", [round(float(x), 5) for x in torch.quantile(ratio, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))])
    return 0


if __name__ == "__main__":
    sys.exit(main())
