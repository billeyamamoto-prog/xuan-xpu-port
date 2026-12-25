import numpy as np, sys
sys.path.insert(0,"/tmp/xuan-xpu-p92")
from p92_ab1_metrics import lpf, rel_l2, cos
R="/tmp/xuan-xpu-p92"
f=np.fromfile(R+"/runs/spectral_ab1_off/dump/mv_full_s0.f32",dtype=np.float32).reshape(24,37,48,84).astype(np.float64)
g=np.fromfile(R+"/runs/spectral_ab1_on_fix1/dump/mv_low_s0.f32",dtype=np.float32).reshape(24,37,48,84).astype(np.float64)
def n(x): return float(np.linalg.norm(x))
f_lp=lpf(f); g_lp=lpf(g); f_hf=f-f_lp; g_hf=g-g_lp
print("||f|| %.3f ||g|| %.3f  ||f_lp|| %.3f ||g_lp|| %.3f  ||f_hf|| %.3f ||g_hf|| %.3f" % (n(f),n(g),n(f_lp),n(g_lp),n(f_hf),n(g_hf)))
print("relL2(g_lp,f_lp) %.4f ; relL2(g_hf,f_hf) %.4f ; cos(f_lp,g_lp) %.4f ; cos(f_hf,g_hf) %.4f" % (rel_l2(g_lp,f_lp), rel_l2(g_hf,f_hf), cos(f_lp,g_lp), cos(f_hf,g_hf)))
# hf projected onto the true null space of the low-res pass: high-pass = x - lpf(x)
# decomposition of g in f's bands: g_lp / g_hf are g's own bands.
# Also: correlation of f_hf with f_lp (orthogonal by construction of the projector? tent LPF is not orthogonal)
print("inner(f_lp,f_hf)/||f||^2 = %.4f" % (float((f_lp*f_hf).sum())/ (n(f)**2)))
# error decomposition: relL2 of eps over low band = ||g_lp - f_lp||^{0.5}
e2 = float(((g-f)**2).sum())
print("eps0^2 =", float(((g-f)**2).sum()/(f**2).sum()), " eps0 =", float(np.sqrt(((g-f)**2).sum()/(f**2).sum())))
print("low part share of eps^2: %.4f ; hf part share: %.4f ; cross: %.4f" % (
  float(((g_lp-f_lp)**2).sum()/e2), float(((g_hf-f_hf)**2).sum()/e2), float(2*((g_lp-f_lp)*(g_hf-f_hf)).sum()/e2)))
# normalized by the band norms
print("hf error rel: %.4f  low error rel: %.4f" % (n(g_hf-f_hf)/n(f_hf), n(g_lp-f_lp)/n(f_lp)))
# full (mv_full) hf fraction vs on
print("hf fraction full %.4f  on %.4f" % (n(f_hf)**2/n(f)**2, n(g_hf)**2/n(g)**2))
# spatial smoothness of the error
print("g vs f x/y smoothness: mean|df/dx| %.4f mean|dg/dx| %.4f" % (float(np.abs(np.diff(f,axis=-1)).mean()), float(np.abs(np.diff(g,axis=-1)).mean())))
