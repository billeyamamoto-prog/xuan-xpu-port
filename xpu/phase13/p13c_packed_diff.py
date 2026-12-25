#!/usr/bin/env python3
"""Phase-13c: per-segment diff of our packed x vs gold packed_h (with the text
rows replaced by the torch-bridge text_emb = gold text_emb) to see what remains
of the input difference."""
import sys
import numpy as np
import torch

import os
G = os.path.join(os.environ.get("P13_WORK", "/tmp/xuan-xpu-p13d/work"), "gold_all/")
S, H = 11221, 5376
segs = [("text", 0, 1231), ("ref_img1", 1231, 1615), ("ref_aud1", 1615, 1745), ("ref_img2", 1745, 6353),
        ("ref_aud2", 6353, 6483), ("audio", 6483, 6613), ("video", 6613, 11221)]


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def rel(a, b):
    a = a.double(); b = b.double()
    return float(((a - b).norm() / (b.norm() + 1e-30)).item())


def main():
    import sys
    sys.path.insert(0, "/tmp/xuan-xpu-p13c/work/xpu/phase13")
    # rebuild our packed x via the step0 test's embed steps is heavy; reuse a dump if present
    import os
    p = os.path.join(os.environ.get("P13_WORK", "/tmp/xuan-xpu-p13d/work"), "packed_ours.bf16")
    if not os.path.exists(p):
        print("run p13c_dump_packed first")
        return 0
    ours = rb(p, (S, H))
    gold = rb(G + "packed_h.bf16", (S, H))
    for nm, a, b in segs:
        print("%-9s rel %.4e  rms ours %.4f gold %.4f" % (nm, rel(ours[a:b], gold[a:b]),
                                                          float(ours[a:b].pow(2).mean().sqrt()), float(gold[a:b].pow(2).mean().sqrt())))
    print("all: %.4e" % rel(ours, gold))
    return 0


if __name__ == "__main__":
    sys.exit(main())
