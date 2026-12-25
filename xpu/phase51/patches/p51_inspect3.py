#!/usr/bin/env python3
"""Phase 51: find columns/elements where the gold audio rows explode and track them backwards."""
import numpy as np
GOLD = "/tmp/xuan-xpu-p51_tmp/golddump/"
AUD = slice(7, 17); VID = slice(17, 37)
def load(nm):
    return np.load(GOLD + nm + ".npy").astype(np.float64)
a49 = load("xp_gold_after_blk49")
mag = np.abs(a49[AUD])
print("after_blk49 audio: >1e4 count", int((mag > 1e4).sum()), ">1e3", int((mag > 1e3).sum()), "of", mag.size)
# top columns by max
colmax = mag.max(axis=0)
idx = np.argsort(colmax)[::-1][:12]
print("top cols by max:", [(int(i), float(colmax[i])) for i in idx])
for c in idx[:4]:
    print("col", c, "audio vals", np.round(a49[AUD, c], 2).tolist())
    for prev in ["xp_gold_after_blk40", "xp_gold_l40_mlp_out", "xp_gold_l40_attn_out", "xp_gold_after_blk30", "xp_gold_after_blk20", "xp_gold_after_blk10"]:
        p = load(prev)
        print("   ", prev, "col audio", np.round(p[AUD, c], 2).tolist(), "| video max %.3g" % np.abs(p[VID, c]).max())
# per-layer: max abs per audio row and the columns claiming largest norm
for nm in ["xp_gold_after_blk0", "xp_gold_after_blk1", "xp_gold_after_blk10", "xp_gold_after_blk20", "xp_gold_after_blk30", "xp_gold_after_blk40"]:
    a = load(nm)
    top = np.argsort(np.abs(a[AUD]).max(axis=0))[::-1][:6]
    print(nm, "top cols", [(int(c), float(np.abs(a[AUD, c]).max())) for c in top], "video same cols max", np.abs(a[VID][:, top]).max())
