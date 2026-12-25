import numpy as np, sys
def read_bin(p):
    with open(p, "rb") as f:
        shape=[int(x) for x in f.readline().split()]
        a=np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
    return a
xpu=read_bin(sys.argv[1])   # [B, S, C_lat, T]
gold=np.load(sys.argv[2])   # [B, C_lat, S, T]
print("xpu", xpu.shape, "gold", gold.shape)
# xuan layout [B,S,C,T] -> comfy [B,C,S,T]
g = xpu.transpose(0,2,1,3)
g = g.reshape(gold.shape) if g.shape != gold.shape else g
a=g.astype(np.float64); b=gold.astype(np.float64)
d=a-b
rel=float(np.linalg.norm(d)/(np.linalg.norm(b)+1e-30))
print("relL2=%.6e maxabs=%.3e finite=%s mean_a=%.6f mean_b=%.6f std_a=%.6f std_b=%.6f" % (rel, np.abs(d).max(), np.isfinite(a).all(), a.mean(), b.mean(), a.std(), b.std()))
