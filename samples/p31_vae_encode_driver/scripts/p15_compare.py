# p15_compare.py — compare raw tensor files (f32 with "<dims>\n" header) or .npy.
# usage: python p15_compare.py a.bin b.bin [--perm c,s,t] [--label name]
import sys, numpy as np

def rd(p):
    if p.endswith(".npy"):
        return np.load(p)
    with open(p, "rb") as f:
        shape = [int(x) for x in f.readline().split()]
        a = np.frombuffer(f.read(), dtype=np.float32).copy()
    return a.reshape(shape)

def metrics(x, g):
    x = x.reshape(-1).astype(np.float64); g = g.reshape(-1).astype(np.float64)
    d = x - g
    rel = float(np.linalg.norm(d) / (np.linalg.norm(g) + 1e-30))
    return dict(relL2=rel, maxabs=float(np.abs(d).max()), meanabs=float(np.abs(d).mean()),
                cos=float(np.dot(x, g) / (np.linalg.norm(x) * np.linalg.norm(g) + 1e-30)),
                finite=bool(np.isfinite(x).all()), xmin=float(x.min()), xmax=float(x.max()),
                gmin=float(g.min()), gmax=float(g.max()))

if __name__ == "__main__":
    a = rd(sys.argv[1]); b = rd(sys.argv[2])
    print("shape", a.shape, b.shape)
    if a.shape != b.shape and a.size == b.size:
        print("reshape to", b.shape); a = a.reshape(b.shape)
    print(metrics(a, b))
