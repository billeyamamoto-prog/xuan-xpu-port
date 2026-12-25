#!/usr/bin/env python3
"""Phase 51 analysis: per-layer audio-row vs video-row divergence (gold vs ours)."""
import json, sys
import numpy as np

GOLD = "/tmp/xuan-xpu-p51_tmp/golddump/"
OURS = "/tmp/xuan-xpu-p51_tmp/dump_full/"
TEXT = slice(0, 7); AUD = slice(7, 17); VID = slice(17, 37)
LAYERS = (0, 1, 10, 20, 30, 40, 49)
rows = {"audio": AUD, "video": VID, "text": TEXT}


def rel(a, b):
    a = np.asarray(a, np.float64).reshape(-1); b = np.asarray(b, np.float64).reshape(-1)
    return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))


def cos(a, b):
    a = np.asarray(a, np.float64).reshape(-1); b = np.asarray(b, np.float64).reshape(-1)
    return float((a * b).sum() / max(1e-300, np.linalg.norm(a) * np.linalg.norm(b)))


def maxabs(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64).reshape(-1) - np.asarray(b, np.float64).reshape(-1))))


def load_bf16(p, shape):
    return np.fromfile(p, dtype=np.uint16).view(np.float32).reshape(shape) if False else \
        np.frombuffer(np.fromfile(p, dtype=np.uint16).tobytes(), dtype=np.float32).reshape(shape) if False else \
        _bf16_to_f32(np.fromfile(p, dtype=np.uint16)).reshape(shape)


def _bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32(x):
    return np.asarray(x, dtype=np.float64)


out = {}
print("== per-layer hidden state: gold after_blk L vs ours xp13b_layer_L (rows: text/audio/video) ==")
out["layers"] = {}
for L in LAYERS:
    g = np.load(GOLD + f"xp_gold_after_blk{L}.npy").astype(np.float64)
    o = load_bf16(OURS + f"xp13b_layer_{L}.bf16", (37, 5376)).astype(np.float64)
    e = {"all": {"rel": rel(o, g), "cos": cos(o, g), "maxabs": maxabs(o, g),
                 "rms_ours": float(np.sqrt((o ** 2).mean())), "rms_gold": float(np.sqrt((g ** 2).mean()))}}
    for nm, sl in rows.items():
        e[nm] = {"rel": rel(o[sl], g[sl]), "cos": cos(o[sl], g[sl]), "maxabs": maxabs(o[sl], g[sl]),
                 "rms_ours": float(np.sqrt((o[sl] ** 2).mean())), "rms_gold": float(np.sqrt((g[sl] ** 2).mean()))}
    out["layers"][str(L)] = e
    print(f"L{L:<2} all {e['all']['rel']:.5f} cos {e['all']['cos']:.6f} | audio {e['audio']['rel']:.5f} cos {e['audio']['cos']:.6f} maxabs {e['audio']['maxabs']:.3f} | video {e['video']['rel']:.5f} cos {e['video']['cos']:.6f} maxabs {e['video']['maxabs']:.3f} | text {e['text']['rel']:.5f}")

# final layer outputs (raw velocity rows)
fa = np.load(GOLD + "xp_gold_final_a.npy").astype(np.float64)
fv = np.load(GOLD + "xp_gold_final_v.npy").astype(np.float64)
oa = np.load(OURS + "out_a.npy").astype(np.float64)
ov = np.load(OURS + "out_v.npy").astype(np.float64)
out["final"] = {"audio": {"rel": rel(oa, fa), "cos": cos(oa, fa), "maxabs": maxabs(oa, fa),
                          "rms_ours": float(np.sqrt((oa ** 2).mean())), "rms_gold": float(np.sqrt((fa ** 2).mean()))},
                "video": {"rel": rel(ov, fv), "cos": cos(ov, fv), "maxabs": maxabs(ov, fv),
                          "rms_ours": float(np.sqrt((ov ** 2).mean())), "rms_gold": float(np.sqrt((fv ** 2).mean()))}}
print("final audio rel %.5f cos %.6f maxabs %.4f rms %.4f/%.4f" % (out["final"]["audio"]["rel"], out["final"]["audio"]["cos"], out["final"]["audio"]["maxabs"], out["final"]["audio"]["rms_ours"], out["final"]["audio"]["rms_gold"]))
print("final video rel %.5f cos %.6f maxabs %.4f rms %.4f/%.4f" % (out["final"]["video"]["rel"], out["final"]["video"]["cos"], out["final"]["video"]["maxabs"], out["final"]["video"]["rms_ours"], out["final"]["video"]["rms_gold"]))
json.dump(out, open("/tmp/xuan-xpu-p51_logs/analysis_layers.json", "w"), indent=1)
