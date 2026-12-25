# p34_gold_compare.py — compare a p34_gold_driver raw output bin against a p14_gold.py npz.
#   usage: p34_gold_compare.py <out.bin> <gold.npz> [--mode=video|moments]
# video  : raw [24,T,H,W] normalized latent -> compare to gold["latent"][0]
# moments: raw [48,T,H,W] raw moments        -> compare to gold["raw_moments"][0]
import sys, json, math
import numpy as np

def read_raw(p):
    with open(p, "rb") as f:
        hdr = f.readline().split()
        c, t, h, w = map(int, hdr)
        a = np.frombuffer(f.read(), dtype=np.float32).reshape(c, t, h, w)
    return a

def stats(a, b, name):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    d = a - b
    rel2 = float(np.linalg.norm(d) / max(np.linalg.norm(b), 1e-12))
    mx = float(np.abs(d).max())
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return dict(name=name, shape=list(a.shape), relL2=rel2, maxabs=mx,
                finite_a=bool(np.isfinite(a).all()), finite_b=bool(np.isfinite(b).all()),
                absmax_a=float(np.abs(a).max()), absmax_b=float(np.abs(b).max()),
                mean_a=float(a.mean()), mean_b=float(b.mean()), std_a=float(a.std()), std_b=float(b.std()),
                cos=float((a.ravel() @ b.ravel()) / max(den, 1e-30)))

if __name__ == "__main__":
    raw, gold = sys.argv[1], sys.argv[2]
    mode = "video"
    for x in sys.argv[3:]:
        if x.startswith("--mode="): mode = x.split("=", 1)[1]
    a = read_raw(raw)
    g = np.load(gold)
    key = "raw_moments" if mode == "moments" else "latent"
    b = g[key][0]
    r = stats(a, b, f"{mode}:xpu_vs_gold")
    r["gold_key"] = key
    r["gold_time_s"] = float(g["time_s"]) if "time_s" in g.files else None
    print(json.dumps(r, indent=1, default=float))
