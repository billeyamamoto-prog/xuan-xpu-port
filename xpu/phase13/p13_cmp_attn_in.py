#!/usr/bin/env python3
"""Phase-13: gold-vs-ours attention-input reconstruction check.

The gold's attn_in_blk0 (= the modulated norm1 output, the input of the qkv
projection) has rms 0.1082 / absmax 4.375; a torch reconstruction from the
gold's in_blk0 + our mod tables gives rms 0.2405 / absmax 11.4 (rel 2.3).  This
script re-derives the gold's modulation tables from the gold's own adaln
weights + t_emb to see whether our mod6 (f16 adaln GEMV) differs from the gold.

Uses the local gold dumps only (no XPU).
SPDX-License-Identifier: Apache-2.0
"""
import sys

import numpy as np
import torch

G = "/tmp/xuan-p13/gold_all/"
B = "/tmp/xuan-p13/blk0/"
CKPT = "/tmp/xuan-p13/ckpt/weights.bin"
S, H = 11221, 5376


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def main():
    xin = rb(G + "in_blk0.bf16", (S, H))
    gain = rb(G + "attn_in_blk0.bf16", (S, H))
    print("gold attn_in rms %.4f absmax %.3f" % (gain.pow(2).mean().sqrt(), gain.abs().max()))
    print("gold in_blk0 rms %.4f absmax %.3f" % (xin.pow(2).mean().sqrt(), xin.abs().max()))
    # per-row ratio gain / norm1(x) gives (1+scale) for the row's mod row
    n = xin * (xin.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt()
    nw = torch.from_numpy(np.fromfile(B + "blocks_0_norm1_weight.f32", dtype=np.float32))
    n = n * nw
    ratio = (gain * n).sum(-1) / (n * n).sum(-1).clamp(min=1e-30)
    # rows per mod row
    mod6 = [rb(B + f"xp_L0_mod6_{i}.bf16", (9, H)) for i in range(6)]
    print("implied (1+scale) per row:", [round(float(ratio[i]), 3) for i in (0, 1, 2, 3, 5, 6, 1000, 5000, 9000)])
    print("our mod6[1] row means:", [round(float(mod6[1][i].mean()), 3) for i in range(9)])
    print("our 1+scale rows means:", [round(float(1 + mod6[1][i].mean()), 3) for i in range(9)])
    # is gold attn_in maybe only the *first* modulated value (with different tables)?
    # compare gold attn_in to norm1(x)*something with a global factor
    k = float((gain * n).sum() / (n * n).sum())
    print("global factor gain ~ k*n: k=%.3f resid rel %.3f" % (k, float(((gain - k * n).norm() / gain.norm()))))


if __name__ == "__main__":
    main()
