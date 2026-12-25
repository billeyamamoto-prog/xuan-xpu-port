#!/usr/bin/env python3
"""Phase-13c: the reference rows in our packed x are still 1.9-2.5e-3 from
gold (text/video/audio rows are now ~exact).  What's different for the ref
rows: the condition noise augmentation (0.999*patchify(latent)+0.001*randn
(Generator(seed))) and the patch proj.  Check in torch that the recipe matches
gold's ref_img/ref_audio rows, and find the remaining difference."""
import numpy as np
import torch
import torch.nn.functional as F

G = "/tmp/xuan-xpu-p13c/work/gold_all/"
REFS = "/tmp/xuan-xpu-p13c/work/samples/p9_ref2va/refs/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376
import sys
sys.path.insert(0, "/tmp/xuan-xpu-p13c/work/xpu/phase13")
from p13_run_helpers import patchify_video, pack_audio  # noqa: E402


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    gold = rb(G + "packed_h.bf16", (S, H))
    refs = torch.load(REFS + "ref_blocks.pt", map_location="cpu", weights_only=False)
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        vw = f.get_tensor("video_patch_proj.weight").to(torch.bfloat16)
        vb = f.get_tensor("video_patch_proj.bias").to(torch.bfloat16)
        aw = f.get_tensor("audio_patch_proj.weight").to(torch.bfloat16)
        ab = f.get_tensor("audio_patch_proj.bias").to(torch.bfloat16)
    segs = [("ref_img1", 1231, 1615), ("ref_aud1", 1615, 1745), ("ref_img2", 1745, 6353), ("ref_aud2", 6353, 6483)]
    # ref img rows (1231-1615) come from the image latent (384 rows); ref_img2 (4608) from the video latent
    vid_parts = []
    for r in refs:
        if r.get("latent") is not None:
            rr = patchify_video(r["latent"]).float()
            g = torch.Generator("cpu").manual_seed(1)
            noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
            rr = 0.999 * rr + 0.001 * noise
            vid_parts.append(rr)
    vrows = torch.cat(vid_parts, dim=0)
    print("vrows", tuple(vrows.shape))
    with torch.no_grad():
        ve = F.linear(vrows.to(dev).to(torch.bfloat16), vw.to(dev), vb.to(dev)).to(torch.bfloat16).cpu()
    gold_refimg = torch.cat([gold[1231:1615], gold[1745:6353]], dim=0)
    print("torch bf16 recipe ref_img rows vs gold: %.4e eq %.4f" % (rel(ve, gold_refimg), float((ve == gold_refimg.to(torch.bfloat16)).float().mean())))
    print("  ref_img1 rows: %.4e  ref_img2 rows: %.4e" % (rel(ve[:384], gold[1231:1615]), rel(ve[384:], gold[1745:6353])))
    # audio rows
    aud_parts = []
    for r in refs:
        if r.get("audio_latent") is not None and int(r.get("ref_audio_t", 0)) > 0:
            aud_parts.append(pack_audio(r["audio_latent"]).float())
    arows = torch.cat(aud_parts, dim=0)
    print("arows", tuple(arows.shape))
    with torch.no_grad():
        ae = F.linear(arows.to(dev).to(torch.bfloat16), aw.to(dev), ab.to(dev)).to(torch.bfloat16).cpu()
    print("torch bf16 recipe ref_audio rows vs gold: %.4e" % rel(ae, torch.cat([gold[1615:1745], gold[6353:6483]], dim=0)))
    # our packed rows (from the dump) vs torch recipe
    ours = rb("/tmp/xuan-xpu-p13c/work/packed_ours.bf16", (S, H))
    print("our packed ref_img rows vs torch recipe: %.4e" % rel(ours[1231:1615], ve[:384]))
    print("our packed ref_img2 rows vs torch recipe: %.4e" % rel(ours[1745:6353], ve[384:]))
    print("our packed ref_img2 rows vs torch recipe: %.4e" % rel(ours[1745:6353], ve[384:]))
    print("our packed ref_img rows vs gold: %.4e; torch recipe vs gold %.4e" % (rel(ours[1231:1615], gold[1231:1615]), rel(ve[:384], gold[1231:1615])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
