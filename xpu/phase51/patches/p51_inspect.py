#!/usr/bin/env python3
"""Phase 51: inspect gold intermediate tensors (shapes, stats, audio row spread)."""
import sys, numpy as np
GOLD = "/tmp/xuan-xpu-p51_tmp/golddump/"
TEXT = slice(0, 7); AUD = slice(7, 17); VID = slice(17, 37)
def st(a):
    a = np.asarray(a, dtype=np.float64)
    return (a.shape, float(np.sqrt((a**2).mean())), float(np.abs(a).max()), float(a.mean()))
for nm in ["xp_gold_packed_h", "xp_gold_in_blk0", "xp_gold_l0_norm1", "xp_gold_l0_attn_in", "xp_gold_l0_attn_out",
           "xp_gold_l0_mlp_out", "xp_gold_after_blk0", "xp_gold_l1_attn_in", "xp_gold_l1_attn_out", "xp_gold_l1_mlp_out",
           "xp_gold_after_blk1", "xp_gold_l10_norm1", "xp_gold_l10_attn_in", "xp_gold_l10_attn_out", "xp_gold_l10_mlp_out",
           "xp_gold_l20_attn_in", "xp_gold_l20_attn_out", "xp_gold_l20_mlp_out", "xp_gold_l49_attn_in", "xp_gold_l49_attn_out",
           "xp_gold_l49_mlp_out", "xp_gold_text_emb", "xp_gold_final_a", "xp_gold_final_v"]:
    try:
        a = np.load(GOLD + nm + ".npy")
    except Exception as e:
        print(nm, "ERR", e); continue
    if a.ndim == 2 and a.shape[0] == 37:
        print(f"{nm:24s} shape {a.shape} all rms {np.sqrt((a.astype(np.float64)**2).mean()):.4g} | text {np.sqrt((a[TEXT].astype(np.float64)**2).mean()):.4g} audio {np.sqrt((a[AUD].astype(np.float64)**2).mean()):.4g} video {np.sqrt((a[VID].astype(np.float64)**2).mean()):.4g}  finite {np.isfinite(a).all()}")
    else:
        print(f"{nm:24s} {st(a)} finite {np.isfinite(a).all()}")
# per-row rms of a few tensors
for nm in ["xp_gold_l0_attn_in", "xp_gold_l10_attn_in", "xp_gold_l20_attn_in", "xp_gold_l30_attn_in", "xp_gold_l40_attn_in", "xp_gold_l49_attn_in"]:
    a = np.load(GOLD + nm + ".npy").astype(np.float64)
    r = np.sqrt((a**2).mean(axis=1))
    print(nm, "per-row rms: text", np.round(r[TEXT], 3).tolist(), "audio", np.round(r[AUD], 3).tolist())
