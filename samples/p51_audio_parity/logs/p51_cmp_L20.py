#!/usr/bin/env python3
"""Phase 51: compare isolated L20 stage dumps vs gold l20 hooks."""
import numpy as np
G = "/tmp/xuan-xpu-p51_tmp/golddump2/"; O = "/tmp/xuan-xpu-p51_tmp/isoL20/"
A = slice(7, 17); V = slice(17, 37)
def bf(p, shape):
    return ((np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(*shape).astype(np.float64)
def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def cos(a, b):
    a = a.reshape(-1); b = b.reshape(-1); return float((a * b).sum() / max(1e-300, np.linalg.norm(a) * np.linalg.norm(b)))
def show(name, ours, gold, gn):
    for nm, sl in (("all", slice(None)), ("audio", A), ("video", V)):
        print(f"  {name:12s} vs {gn:10s} {nm:5s} rel {rel(ours[sl], gold[sl]):.5f} cos {cos(ours[sl], gold[sl]):.6f} rms o {np.sqrt((ours[sl]**2).mean()):.4g} g {np.sqrt((gold[sl]**2).mean()):.4g} maxabs {np.abs(ours[sl]-gold[sl]).max():.4g}")
g = lambda n: np.load(G + n + ".npy").astype(np.float64)
show("prologue", bf(O + "xp13b_s20_prologue.bf16", (37, 5376)), g("l20_norm1"), "norm1")
show("qkv_pre", bf(O + "xp13b_s20_qkv.bf16", (37, 21504)), g("l20_qkv"), "qkv(pre-rope)")
show("delta1", bf(O + "xp13b_s20_delta1.bf16", (37, 5376)), g("l20_out_proj"), "out_proj")
# prologue2 vs gold norm2*mod? norm2 gold is the RMSNorm output pre-mod: compare our prologue2 with gold norm2 (pre-mod differ), skip
show("fc1", bf(O + "xp13b_s20_fc1.bf16", (37, 28672)), g("l20_fc1"), "fc1")
show("delta2", bf(O + "xp13b_s20_delta2.bf16", (37, 5376)), g("l20_fc2"), "fc2")
show("x2", bf(O + "xp13b_s20_x2.bf16", (37, 5376)), g("l20_out"), "block_out")
