#!/usr/bin/env python3
"""Phase 51: inspect gold tensors at mid layers (gaussianity, per-row stats)."""
import numpy as np
GOLD = "/tmp/xuan-xpu-p51_tmp/golddump/"
AUD = slice(7, 17)
def mom(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    m = a.mean(); s = a.std()
    k = ((a - m) ** 4).mean() / s ** 4
    return m, s, float(k), float(np.abs(a).max())
for nm in ["xp_gold_packed_h", "xp_gold_l0_attn_in", "xp_gold_after_blk0", "xp_gold_after_blk1", "xp_gold_after_blk10",
           "xp_gold_after_blk20", "xp_gold_l20_attn_out", "xp_gold_l20_mlp_out", "xp_gold_after_blk30",
           "xp_gold_l30_attn_out", "xp_gold_l30_mlp_out", "xp_gold_after_blk40", "xp_gold_l40_attn_out", "xp_gold_l40_mlp_out",
           "xp_gold_after_blk49", "xp_gold_l49_attn_in", "xp_gold_l49_attn_out", "xp_gold_l49_mlp_out"]:
    a = np.load(GOLD + nm + ".npy").astype(np.float64)
    print(f"{nm:26s} audio mean/std/kurt/max = {mom(a[AUD])[0]:+.4g} {mom(a[AUD])[1]:.4g} {mom(a[AUD])[2]:.2f} {mom(a[AUD])[3]:.4g} | video mean/std/kurt = {mom(a[17:37])[0]:+.4g} {mom(a[17:37])[1]:.4g} {mom(a[17:37])[2]:.2f}")
# per-row stats audio rows for after_blk49
a = np.load(GOLD + "xp_gold_after_blk49.npy").astype(np.float64)
for r in range(7, 17):
    x = a[r]
    print("audio row", r, "mean %.4g std %.4g max %.4g npts" % (x.mean(), x.std(), np.abs(x).max()))
# check if audio rows 12-16 identical or near identical
for r in range(11, 17):
    print("diff row", r, "vs row 12:", float(np.abs(a[r] - a[12]).max()), "rms", float(np.sqrt(((a[r]-a[12])**2).mean())))
