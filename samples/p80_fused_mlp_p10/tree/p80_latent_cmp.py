#!/usr/bin/env python3
"""Phase-80: compare the p80 MLP-only final_latents.pt against the old anchor
(p76_off_step1, sha256 be08db94...) and report finite/NaN counts per tensor."""
import sys, json, hashlib
import torch, numpy as np

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def stats(pa, pb):
    a = torch.load(pa, map_location="cpu"); b = torch.load(pb, map_location="cpu")
    out = {}
    for k in ("video_latent", "audio_latent"):
        x = a[k].float().numpy().astype(np.float64); y = b[k].float().numpy().astype(np.float64)
        n = x.size
        nan_a = int(np.isnan(x).sum()); nan_b = int(np.isnan(y).sum())
        inf_a = int(np.isinf(x).sum()); inf_b = int(np.isinf(y).sum())
        fin_a = bool(np.isfinite(x).all()); fin_b = bool(np.isfinite(y).all())
        rec = {"shape": list(a[k].shape), "n": int(n), "nan_a": nan_a, "inf_a": inf_a, "nan_b": nan_b, "inf_b": inf_b,
               "finite_a": fin_a, "finite_b": fin_b, "dtype": str(a[k].dtype)}
        if fin_a and fin_b:
            d = x - y
            rel = float(np.sqrt((d**2).mean()) / np.sqrt((x**2).mean())) if np.sqrt((x**2).mean()) > 0 else float("nan")
            cos = float((x*y).sum() / (np.sqrt((x**2).sum()) * np.sqrt((y**2).sum())))
            rec.update({"relL2": rel, "cos": cos, "bit_identical": bool(np.array_equal(a[k].numpy(), b[k].numpy())),
                        "max_abs_diff": float(np.abs(d).max()), "rms_a": float(np.sqrt((x**2).mean())), "rms_b": float(np.sqrt((y**2).mean()))})
        else:
            # count non-finite per channel / frame for the video tensor
            if k == "video_latent":
                arr = a[k].numpy()
                bad = ~np.isfinite(arr)
                rec["nonfinite_by_channel"] = bad.sum(axis=(0,2,3,4)).tolist()
                rec["nonfinite_by_frame"] = bad.sum(axis=(0,1,3,4)).tolist()
            rec["relL2"] = float("nan"); rec["cos"] = float("nan")
        out[k] = rec
    return out

pa, pb = sys.argv[1], sys.argv[2]
print(json.dumps({"sha_a": sha(pa), "sha_b": sha(pb), "stats": stats(pa, pb)}, indent=1))
