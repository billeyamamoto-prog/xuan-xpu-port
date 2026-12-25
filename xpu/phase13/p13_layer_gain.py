#!/usr/bin/env python3
"""Phase-13: layer gain table of the gold (reference) Ref2VA conditioning:
per-layer relative change (after vs in) and magnitudes.  Local CPU only, uses
the gold's dumped states (gold_all).  This documents that the conditioning is
chaotic (late layers blow up) and that the earlier layers are where the refs
and the text conditioning produce the largest state changes.

Usage: p13_layer_gain.py GOLD_DIR
SPDX-License-Identifier: Apache-2.0
"""
import sys

import numpy as np
import torch

G = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p13/work/gold_all"
S, H = 11221, 5376


def rb(name):
    return torch.from_numpy(np.fromfile(f"{G}/{name}.bf16", dtype=np.uint16)).view(torch.bfloat16).reshape(S, H).float()


def rel(a, b):
    a = a.double(); b = b.double()
    return float(((a - b).norm() / (b.norm() + 1e-30)).item())


if __name__ == "__main__":
    print("layer  relL2(after,in)  rms_in  rms_after  absmax_after")
    for L in range(50):
        x = rb(f"in_blk{L}")
        y = rb(f"after_blk{L}")
        print(f"{L:5d}  {rel(y, x):12.4e}  {x.pow(2).mean().sqrt():8.1f}  {y.pow(2).mean().sqrt():9.1f}  {y.abs().max():10.3g}")
