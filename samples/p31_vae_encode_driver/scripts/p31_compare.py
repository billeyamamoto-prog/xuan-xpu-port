# p31_compare.py — compare raw-tensor bins (text header "<dims>\n" + f32) and compute relL2/maxabs.
# audio: xpu output [B,S,C,T] (xuan layout) vs gold [B,C,S,T] (comfy) -> permute.
import sys, numpy as np
def rd(p):
    with open(p, "rb") as f:
        shape = [int(x) for x in f.readline().split()]
        return np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
if __name__ == "__main__":
    mode, pa, pb = sys.argv[1], sys.argv[2], sys.argv[3]
    a = rd(pa); b = rd(pb)
    if mode == "audio":
        a = a.transpose(0, 2, 1, 3).reshape(b.shape)
    d = a.astype(np.float64) - b.astype(np.float64)
    rel = float(np.linalg.norm(d) / (np.linalg.norm(b.astype(np.float64)) + 1e-30))
    print("relL2=%.6e maxabs=%.3e finite=%s" % (rel, np.abs(d).max(), np.isfinite(a).all()))
