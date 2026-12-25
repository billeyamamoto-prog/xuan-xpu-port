#!/usr/bin/env python3
"""Phase-91: CPU-only latent comparison of a p91 spectral run vs the p90 anchor.
Loads two final_latents.pt on CPU (no XPU tensor, no GPU kernel), reports for
the video and audio latents: relL2, cosine, maxabs, meanabs, finite, bit-equal,
and per-timestep relL2; plus the on/speed quality gates (video relL2 <= 2e-2 /
4e-2; audio bit-identical expected since the audio path is untouched).
usage: python3 p91_latent_cmp.py <anchor.pt> <run.pt> [relL2_threshold] [json_out]
"""
import sys, json, hashlib
import torch

anchor, run = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 2e-2
out_json = sys.argv[4] if len(sys.argv) > 4 else None

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

A = torch.load(anchor, map_location="cpu", weights_only=False)
B = torch.load(run, map_location="cpu", weights_only=False)
res = {"anchor": anchor, "anchor_sha256": sha(anchor), "run": run, "run_sha256": sha(run), "relL2_threshold": thr}
for key in ("video_latent", "audio_latent"):
    a = A[key].float(); b = B[key].float()
    assert a.shape == b.shape, (a.shape, b.shape)
    diff = (b - a)
    den = a.pow(2).sum().sqrt().clamp_min(1e-30)
    rel = (diff.pow(2).sum().sqrt() / den).item()
    cos = (a.flatten().double() @ b.flatten().double()).item() / (a.flatten().double().norm().item() * b.flatten().double().norm().item() + 1e-30)
    finite = bool(torch.isfinite(b).all())
    same = bool(torch.equal(a, b))
    d = {"shape": list(a.shape), "relL2": rel, "cosine": cos, "maxabs": diff.abs().max().item(),
         "meanabs": diff.abs().mean().item(), "anchor_rms": a.pow(2).mean().sqrt().item(),
         "run_rms": b.pow(2).mean().sqrt().item(), "finite": finite, "bit_equal": same,
         "anchor_norm": a.norm().item(), "run_norm": b.norm().item()}
    if key == "video_latent":
        # per latent-frame (t) relL2
        per_t = []
        for t in range(a.shape[2]):
            at = a[:, :, t]; bt = b[:, :, t]
            per_t.append(round((((bt - at).pow(2).sum().sqrt()) / at.pow(2).sum().sqrt().clamp_min(1e-30)).item(), 5))
        d["relL2_per_latent_t"] = per_t
    res[key] = d
res["gate_video_relL2"] = "PASS" if res["video_latent"]["relL2"] <= thr else "FAIL"
res["gate_audio_bit_identical"] = "PASS" if res["audio_latent"]["bit_equal"] else "NOTE:not bit-identical"
res["gate_finite"] = "PASS" if (res["video_latent"]["finite"] and res["audio_latent"]["finite"]) else "FAIL"
print(json.dumps(res, indent=1))
if out_json:
    json.dump(res, open(out_json, "w"), indent=1)
