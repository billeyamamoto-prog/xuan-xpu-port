#!/usr/bin/env python3
"""Compare our mod6 tables vs gold adaln tables per (chunk, tag) for L0/20/49."""
import numpy as np
G = np.load("/tmp/xuan-xpu-p51_tmp/gold_blocks_adaln.npz")
names = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
def rel(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / max((b * b).sum(), 1e-300)))
for L in (0, 20, 49):
    mod6 = np.load(f"/tmp/xuan-xpu-p51_tmp/mod6_L{L}.npy")
    m = ((mod6.astype(np.uint32) << 16).view(np.float32)).reshape(6, 3, 3, 5376)  # chunk, trow, tag, col
    print("== L", L)
    for c in range(6):
        g = G[f"L{L}_c{c}"]  # [3, 5376] rows tag
        for tag in range(3):
            print(f"  {names[c]:10s} tag{tag} ours(t=1.0 row) vs gold rel {rel(m[c,0,tag], g[tag]):.5f}  mean ours {m[c,0,tag].mean():+.4f} gold {g[tag].mean():+.4f}")
