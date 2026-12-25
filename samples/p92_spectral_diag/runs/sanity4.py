import numpy as np, sys
sys.path.insert(0,"/tmp/xuan-xpu-p92")
from p92_ab1_metrics import lpf, rel_l2, cos
f=np.fromfile("/tmp/xuan-xpu-p92/runs/spectral_ab1_off/dump/mv_full_s0.f32",dtype=np.float32).reshape(24,37,48,84).astype(np.float64)
x=np.fromfile("/tmp/xuan-xpu-p92/runs/spectral_ab1_off/dump/xv_full_s0.f32",dtype=np.float32).reshape(24,37,48,84).astype(np.float64)
def grad(a):
    return np.sqrt((np.diff(a,axis=-1)**2).mean() + (np.diff(a,axis=-2)**2).mean())
lf=lpf(f)
print("relL2(lpf(mv_full), mv_full) =", rel_l2(lf,f), " cos =", cos(lf,f))
print("grad mv_full %.4f  grad lpf(mv_full) %.4f  ratio %.4f" % (grad(f), grad(lf), grad(lf)/grad(f)))
lx=lpf(x)
print("input latent: relL2(lpf(x),x) =", rel_l2(lx,x), " grad x %.4f grad lpf(x) %.4f ratio %.4f" % (grad(x), grad(lx), grad(lx)/grad(x)))
# energy fractions of mv_full's hf
print("hf energy frac mv_full %.4f ; input x %.4f" % (np.sqrt(((f-lf)**2).mean())/np.sqrt((f**2).mean()), np.sqrt(((x-lx)**2).mean())/np.sqrt((x**2).mean())))
