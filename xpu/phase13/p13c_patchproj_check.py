#!/usr/bin/env python3
"""Phase-13c: the remaining packed-x difference after the text bridge is in the
target/ref rows (1.9-3.1e-3).  Check whether torch's F.linear (f32) reproduces
gold's packed video rows from the noise patchify -> if yes, the patch-proj f32
accumulation order is the cause (our kernel is a serial dot product; torch uses
oneDNN f32 GEMM)."""
import numpy as np
import torch
import torch.nn.functional as F

G = "/tmp/xuan-xpu-p13c/work/gold_all/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376
sys_path = "/tmp/xuan-xpu-p13c/work/xpu/phase13"
import sys
sys.path.insert(0, sys_path)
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
    gen = torch.Generator("cpu").manual_seed(1)
    noise_v = torch.randn((1, 24, 12, 48, 32), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 32, 2, 65), generator=gen, dtype=torch.float32)
    vrows = patchify_video(noise_v).float().contiguous()   # [4608,96]
    arows = pack_audio(noise_a).float().contiguous()       # [130,32]
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        vw = f.get_tensor("video_patch_proj.weight"); vb = f.get_tensor("video_patch_proj.bias")
        aw = f.get_tensor("audio_patch_proj.weight"); ab = f.get_tensor("audio_patch_proj.bias")
    with torch.no_grad():
        ve = F.linear(vrows.to(dev), vw.to(dev), vb.to(dev)).to(torch.bfloat16).cpu()
        ae = F.linear(arows.to(dev), aw.to(dev), ab.to(dev)).to(torch.bfloat16).cpu()
    print("torch f32 patch proj video vs gold video rows: %.4e eq %.4f" % (rel(ve, gold[6613:11221]), float((ve == gold[6613:11221].to(torch.bfloat16)).float().mean())))
    print("torch f32 patch proj audio vs gold audio rows: %.4e eq %.4f" % (rel(ae, gold[6483:6613]), float((ae == gold[6483:6613].to(torch.bfloat16)).float().mean())))
    # compare with our packed x (from the dump)
    import os
    if os.path.exists("/tmp/xuan-xpu-p13c/work/packed_ours.bf16"):
        ours = rb("/tmp/xuan-xpu-p13c/work/packed_ours.bf16", (S, H))
        print("our packed video vs gold: %.4e  our packed audio vs gold: %.4e" % (rel(ours[6613:11221], gold[6613:11221]), rel(ours[6483:6613], gold[6483:6613])))
        print("our packed video vs torch-F.linear: %.4e" % rel(ours[6613:11221], ve))
    return 0


if __name__ == "__main__":
    sys.exit(main())
