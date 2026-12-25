# p14_compare.py — compare XPU driver raw output (header + f32) against gold npz latent.
import sys, numpy as np, json
def read_raw(p):
    with open(p, "rb") as f:
        hdr = f.readline().split()
        c, t, h, w = map(int, hdr)
        a = np.frombuffer(f.read(), dtype=np.float32).reshape(c, t, h, w)
    return a
def stats(a, b, name):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    d = a - b
    rel2 = float(np.linalg.norm(d) / max(np.linalg.norm(b), 1e-12))
    mx = float(np.abs(d).max())
    return dict(name=name, shape_a=list(a.shape), shape_b=list(b.shape), relL2=rel2, maxabs=mx,
                mean_a=float(a.mean()), mean_b=float(b.mean()), std_a=float(a.std()), std_b=float(b.std()),
                finite=bool(np.isfinite(a).all()), absmax_a=float(np.abs(a).max()),
                cos=float((a.ravel() @ b.ravel()) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)))
if __name__ == "__main__":
    raw, gold, out = sys.argv[1], sys.argv[2], sys.argv[3]
    a = read_raw(raw)
    g = np.load(gold)
    b = g["latent"][0]
    # raw is [24, T, H, W] or 48ch moments
    if a.shape[0] == 48:
        a = a[:24]
        b = g["raw_moments"][0][:24] if "raw_moments" in g else b
    r = stats(a, b, "latent")
    r["gold_time_s"] = float(g["time_s"]) if "time_s" in g else None
    print(json.dumps(r, indent=1))
    np.save(out, r, allow_pickle=True)
