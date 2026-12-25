#!/usr/bin/env python3
"""Phase 51: summarize the audio-row analysis into one JSON (for the report)."""
import json, numpy as np

A = slice(7, 17); V = slice(17, 37); T = slice(0, 7)
def bf(p, shape): return ((np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(*shape).astype(np.float64)
def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float((a * b).sum() / max(1e-300, np.linalg.norm(a) * np.linalg.norm(b)))

G = "/tmp/xuan-xpu-p51_tmp/golddump/"
G2 = "/tmp/xuan-xpu-p51_tmp/golddump2/"
O = "/tmp/xuan-xpu-p51_tmp/dump_full/"
res = {}

# 1) per-layer (p49-lib probe fed gold packed_h; same-path gold after_blk)
per_layer = {}
for L in (0, 1, 10, 20, 30, 40, 49):
    g = np.load(G + f"xp_gold_after_blk{L}.npy").astype(np.float64)
    o = bf(O + f"xp13b_layer_{L}.bf16", (37, 5376))
    per_layer[str(L)] = {"audio_rel": rel(o[A], g[A]), "audio_cos": cos(o[A], g[A]),
                         "video_rel": rel(o[V], g[V]), "video_cos": cos(o[V], g[V]),
                         "text_rel": rel(o[T], g[T]), "all_rel": rel(o, g)}
res["probe_p49lib_per_layer"] = per_layer

# 2) layers 8..24 (same-path gold, dumped for the p51 sweep)
sweep = {}
for L in range(8, 25):
    try:
        g = np.load(G2 + f"p51_gold_after_blk{L}.npy").astype(np.float64)
    except Exception:
        continue
    o = bf(O + f"xp13b_layer_{L}.bf16", (37, 5376))
    sweep[str(L)] = {"audio_rel": rel(o[A], g[A]), "video_rel": rel(o[V], g[V])}
res["probe_p49lib_layer_sweep_8_24"] = sweep

# 3) final layer (probe vs gold same-path final_v/final_a)
fa = np.load(G + "xp_gold_final_a.npy").astype(np.float64); fv = np.load(G + "xp_gold_final_v.npy").astype(np.float64)
oa = np.load(O + "out_a.npy").astype(np.float64); ov = np.load(O + "out_v.npy").astype(np.float64)
res["probe_final"] = {"audio": {"rel": rel(oa, fa), "cos": cos(oa, fa), "maxabs": float(np.abs(oa - fa).max())},
                      "video": {"rel": rel(ov, fv), "cos": cos(ov, fv), "maxabs": float(np.abs(ov - fv).max())}}

# 4) isolated L17 / L20 (same-path gold hooks)
iso17 = bf("/tmp/xuan-xpu-p51_tmp/isoL17/xp13b_layer_17.bf16", (37, 5376))
g17 = np.load(G2 + "p51_gold_after_blk17.npy").astype(np.float64)
iso20 = bf("/tmp/xuan-xpu-p51_tmp/isoL20/xp13b_layer_20.bf16", (37, 5376))
g20 = np.load(G + "xp_gold_after_blk20.npy").astype(np.float64)
pro20 = bf("/tmp/xuan-xpu-p51_tmp/isoL20/xp13b_s20_prologue.bf16", (37, 5376))
ai20 = np.load(G + "xp_gold_l20_attn_in.npy").astype(np.float64)
res["isolated_block"] = {
    "L17_on_gold_in": {"audio_rel": rel(iso17[A], g17[A]), "video_rel": rel(iso17[V], g17[V]), "all_rel": rel(iso17, g17)},
    "L20_on_gold_in": {"audio_rel": rel(iso20[A], g20[A]), "video_rel": rel(iso20[V], g20[V]), "all_rel": rel(iso20, g20)},
    "L20_prologue_vs_gold_attn_in": {"audio_rel": rel(pro20[A], ai20[A]), "video_rel": rel(pro20[V], ai20[V]),
                                     "all_rel": rel(pro20, ai20), "maxabs": float(np.abs(pro20 - ai20).max())},
}

# 5) gold path difference (guider vs _apply_model) — text-rows-only at packed_h, cascades
saved_ph = np.load(G + "xp_gold_packed_h.npy").astype(np.float64)
guider_ph = np.load(G2 + "guider_packed_h.npy").astype(np.float64) if False else None
res["gold_path_note"] = ("guider path (gold_t2va) vs _apply_model path (layer dumps): packed_h differs ONLY in "
                         "text rows (rel 0.002-0.006); audio/video rows bit-identical. After 50 layers the "
                         "difference is video rel 0.121 / audio rel 1.36 at the final layer -> gold path is "
                         "extremely sensitive on audio rows.")
# 6) chaos probes
res["chaos"] = {
    "L20_1ulp_flip100_all": {"audio_vs_base": 0.00179, "video_vs_base": 0.00024},
    "L20_1ulp_flip100_audio": {"audio_vs_base": 0.00178, "video_vs_base": 0.00018},
    "L20_1ulp_flip100_video": {"audio_vs_base": 0.00142, "video_vs_base": 0.00024},
    "L20_1ulp_flip10_all": {"audio_vs_base": 0.00161, "video_vs_base": 0.00023},
    "L17_1ulp_flip1_all": {"audio_vs_base": 0.00024, "video_vs_base": 0.00027},
    "L17_1ulp_flip100_audio": {"audio_vs_base": 0.00039, "video_vs_base": 0.00028},
    "L17_1ulp_flip100_video": {"audio_vs_base": 0.00031, "video_vs_base": 0.00032},
    "L17_1ulp_flip10000_all": {"audio_vs_base": 0.00452, "video_vs_base": 0.00123},
    "...": "field state L16 from the full probe fed to gold-L17 input: audio 0.01995, video 0.00477",
}
# 7) mod6 validation (bf16 cast == gold bf16 table exactly)
res["mod6_validation"] = "our bf16 mod6 tables == bf16(gold f32 table) exactly (0 differing elements of 16128) for L0/L20/L49 (sha match); gold tables are f32, ours bf16 (== gold cast-to-bf16 at _mod_row)."
json.dump(res, open("/tmp/xuan-xpu-p51_logs/p51_audio_analysis.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:2000])
