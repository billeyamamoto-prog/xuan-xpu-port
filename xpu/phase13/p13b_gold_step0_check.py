#!/usr/bin/env python3
"""Phase-13b: inspect the gold step0.pt flattened layout (x_v is the packed
sampler x at timestep=1 in flat form: video rows + audio rows)."""
import sys

import numpy as np
import torch

G = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p13b/work/gold_all/step0.pt"
d = torch.load(G, map_location="cpu", weights_only=False)
x = d["x_v"].float().reshape(-1)
print("x len", x.numel(), " out len", d["out_v"].numel(), " timestep", d["timestep"])
print("rms all", float(x.pow(2).mean().sqrt()))
# 4608 video rows x 96 = 442368; 130 audio rows x 32 = 4160; total 446528
nv = 4608 * 96
print("rms video-part", float(x[:nv].pow(2).mean().sqrt()), "audio-part", float(x[nv:].pow(2).mean().sqrt()))
print("first 5", x[:5].tolist())
print("video-part as [4608,96] rms", float(x[:nv].reshape(-1, 96).pow(2).mean().sqrt()))
