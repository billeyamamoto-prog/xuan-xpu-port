#!/usr/bin/env python3
"""Phase 51: stage-by-stage comparison gold vs ours for a single block (L0) using the
P13B_DUMP_STAGES=0 dump + gold intermediates (norm1, attn_in, attn_out, mlp_out, after)."""
import numpy as np
GOLD = "/tmp/xuan-xpu-p51_tmp/golddump/"
OURS = "/tmp/xuan-xpu-p51_tmp/dump_full/"
def bf16(p, n):
    return ((np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(n[0], n[1]).astype(np.float64)
def rel(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def cos(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    return float((a * b).sum() / max(1e-300, np.linalg.norm(a) * np.linalg.norm(b)))
A = slice(7, 17); V = slice(17, 37); T = slice(0, 7)
def show(name, ours, gold, goldname):
    for nm, sl in (("all", slice(None)), ("audio", A), ("video", V)):
        print(f"  {name:10s} vs gold {goldname:9s} {nm:5s} rel {rel(ours[sl], gold[sl]):.5f} cos {cos(ours[sl], gold[sl]):.6f} rms ours {np.sqrt((ours[sl]**2).mean()):.4g} gold {np.sqrt((gold[sl]**2).mean()):.4g} maxabs {np.abs(ours[sl]-gold[sl]).max():.4g}")
print("== L0 stages (ours p13b dump s0) vs gold L0 intermediates (golddump2 hooks)")
G2 = "/tmp/xuan-xpu-p51_tmp/golddump2/"
g = lambda n: np.load(G2 + f"l0_{n}.npy").astype(np.float64)
pro = bf16(OURS + "xp13b_s0_prologue.bf16", (37, 5376))
show("prologue", pro, np.load(GOLD + "xp_gold_l0_attn_in.npy").astype(np.float64), "attn_in")
show("prologue", pro, g("norm1") * (1 + np.load(GOLD + "p50_goldk_mod1.npy").astype(np.float64)[0].take(range(0,1),axis=0)) @ np.eye(5376)[:0].T if False else pro, "skip")
att = bf16(OURS + "xp13b_s0_attn.bf16", (37, 7168))
qkv = bf16(OURS + "xp13b_s0_qkv.bf16", (37, 21504))
qr = bf16(OURS + "xp13b_s0_qkv_rope.bf16", (37, 21504))
x1 = bf16(OURS + "xp13b_s0_x1.bf16", (37, 5376))
p2 = bf16(OURS + "xp13b_s0_prologue2.bf16", (37, 5376))
fc1 = bf16(OURS + "xp13b_s0_fc1.bf16", (37, 28672))
sw = bf16(OURS + "xp13b_s0_swiglu.bf16", (37, 14336))
d2 = bf16(OURS + "xp13b_s0_delta2.bf16", (37, 5376))
x2 = bf16(OURS + "xp13b_s0_x2.bf16", (37, 5376))
show("fc1", fc1, g("fc1"), "fc1")
show("delta2", d2, g("fc2"), "fc2")
show("x2", x2, np.load(GOLD + "xp_gold_after_blk0.npy").astype(np.float64), "after_blk0")
q = qr.reshape(37, 3, 56, 128)
print("qkv_rope q rms %.4g audio %.4g video %.4g | k rms audio %.4g video %.4g" % (np.sqrt((q[:,0]**2).mean()), np.sqrt((q[A,0]**2).mean()), np.sqrt((q[V,0]**2).mean()), np.sqrt((q[A,1]**2).mean()), np.sqrt((q[V,1]**2).mean())))
qa = q[A, 0]; ka = q[:, 1]
logits = np.einsum("qhd,khd->hqk", qa, ka) / np.sqrt(128.0)
print("logits audio-query: max over keys per head (mean) %.3g, std %.3g" % (logits.max(axis=2).mean(), logits.std()))
sm = np.exp(logits - logits.max(axis=2, keepdims=True)); sm /= sm.sum(axis=2, keepdims=True)
print("attn probs: max prob mean %.4g; audio->audio mass %.4g; audio->video mass %.4g; audio->text %.4g" % (sm.max(axis=2).mean(), sm[:, :, :, 7:17].sum(axis=2).mean(), sm[:, :, :, 17:37].sum(axis=2).mean(), sm[:, :, :, 0:7].sum(axis=2).mean()))
