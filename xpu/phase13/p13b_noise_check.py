#!/usr/bin/env python3
"""Phase-13b: check the gold step0.pt x_v (packed sampler x at sigma=1) against
our noise generation (torch.randn(Generator(seed)) video then audio) and the
patchify order."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/tmp/xuan-xpu-p13b/work/xpu/phase13")
from p13_run_helpers import patchify_video, pack_audio  # noqa: E402

d = torch.load("/tmp/xuan-xpu-p13b/work/gold_all/step0.pt", map_location="cpu", weights_only=False)
x = d["x_v"].float().reshape(-1)
nv = 4608 * 96
gv = x[:nv].reshape(4608, 96)
ga = x[nv:].reshape(130, 32)
gen = torch.Generator("cpu").manual_seed(1)
noise_v = torch.randn((1, 24, 12, 48, 32), generator=gen, dtype=torch.float32)
noise_a = torch.randn((1, 32, 2, 65), generator=gen, dtype=torch.float32)
vrows = patchify_video(noise_v).float()   # [4608, 96]
arows = pack_audio(noise_a).float()       # [130, 32]


def rel(a, b):
    a = a.double(); b = b.double()
    return float((a - b).norm() / (b.norm() + 1e-30))


print("our video rows vs gold x_v video:", rel(vrows, gv), " rms ours %.4f gold %.4f" % (
    float(vrows.pow(2).mean().sqrt()), float(gv.pow(2).mean().sqrt())))
print("our audio rows vs gold x_v audio:", rel(arows, ga), " rms ours %.4f gold %.4f" % (
    float(arows.pow(2).mean().sqrt()), float(ga.pow(2).mean().sqrt())))
print("first 5 ours:", vrows[0, :5].tolist())
print("first 5 gold:", gv[0, :5].tolist())
print("gold first 5 values:", gv[0, :5].tolist())
# maybe the gold x_v is NOT the noise but the embedded? no, 96 dims.
