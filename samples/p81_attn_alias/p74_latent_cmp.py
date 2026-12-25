import sys, torch, numpy as np, json
def stats(pa, pb):
    a = torch.load(pa, map_location="cpu"); b = torch.load(pb, map_location="cpu")
    out = {}
    for k in ("video_latent", "audio_latent"):
        x = a[k].float().numpy().astype(np.float64); y = b[k].float().numpy().astype(np.float64)
        d = x - y
        rel = float(np.sqrt((d**2).mean()) / np.sqrt((x**2).mean()))
        cos = float((x*y).sum() / (np.sqrt((x**2).sum()) * np.sqrt((y**2).sum())))
        out[k] = {"relL2": rel, "cos": cos, "bit_identical": bool(np.array_equal(a[k].numpy(), b[k].numpy())),
                  "max_abs_diff": float(np.abs(d).max()), "finite_a": bool(np.isfinite(x).all()), "finite_b": bool(np.isfinite(y).all()),
                  "rms_a": float(np.sqrt((x**2).mean())), "rms_b": float(np.sqrt((y**2).mean()))}
    return out
print(json.dumps(stats(sys.argv[1], sys.argv[2]), indent=1))
