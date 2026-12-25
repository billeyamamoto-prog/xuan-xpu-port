# p37_compare.py — metrics for Phase 37 parity: relL2 / maxabs / meanabs / cos /
# finite between an XPU output and a gold (or base-vs-fast) raw tensor file
# ("<dims>\n" + f32).  Also writes a small JSON line for summarisation.
# usage: python p37_compare.py xpu.bin gold.bin [--label NAME] [--json OUT.jsonl]
import sys, json, argparse
import numpy as np

def rd(p):
    with open(p, "rb") as f:
        shape = [int(x) for x in f.readline().split()]
        a = np.frombuffer(f.read(), dtype=np.float32).copy()
    return a.reshape(shape)

def metrics(x, g):
    x = x.reshape(-1).astype(np.float64); g = g.reshape(-1).astype(np.float64)
    d = x - g
    nx = np.linalg.norm(x); ng = np.linalg.norm(g)
    return dict(relL2=float(np.linalg.norm(d) / (ng + 1e-30)),
                maxabs=float(np.abs(d).max()), meanabs=float(np.abs(d).mean()),
                cos=float(np.dot(x, g) / (nx * ng + 1e-30)),
                finite=bool(np.isfinite(x).all() and np.isfinite(g).all()),
                n=int(x.size), xmin=float(x.min()), xmax=float(x.max()),
                gmin=float(g.min()), gmax=float(g.max()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xpu"); ap.add_argument("gold")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    x = rd(a.xpu); g = rd(a.gold)
    if x.shape != g.shape and x.size == g.size:
        x = x.reshape(g.shape)
    m = metrics(x, g)
    m["label"] = a.label; m["xpu_shape"] = str(list(x.shape))
    print(json.dumps(m))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(m) + "\n")
