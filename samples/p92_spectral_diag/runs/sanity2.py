import numpy as np, sys
sys.path.insert(0,"/tmp/xuan-xpu-p92")
R="/tmp/xuan-xpu-p92"
mv_low=np.fromfile(R+"/runs/spectral_ab1_on_fix1/dump/mv_low_s0.f32",dtype=np.float32).reshape(24,37,48,84)
vr=np.fromfile(R+"/runs/spectral_ab1_on_fix1/dump/vrows_low_s0.f32",dtype=np.float32).reshape((37*32*56)//4,96)
print("vrows rms", float(np.sqrt((vr.astype(np.float64)**2).mean())), "absmax", float(np.abs(vr).max()))
from p92_ab1_metrics import bilinear_to
def rel(a,b):
    a=a.astype(np.float64); b=b.astype(np.float64); return float(np.linalg.norm(a-b)/np.linalg.norm(b))
# variant p: vrows [T*(h//2)*(w//2), 96] row-major patch order [t, i, j]
v=vr.reshape(37,16,28,4,24).transpose(0,4,1,3,2).reshape(37,24,16*2,28*2)
up=bilinear_to(v,(48,84))
print("variant p (row-major patch) relL2 vs mv_low", rel(up.transpose(1,0,2,3), mv_low), "rms", float(np.sqrt((up**2).mean())))
# variant q: column-major (j,i) order
v2=vr.reshape(37,28,16,4,24).transpose(0,4,2,3,1).reshape(37,24,32,56)
up2=bilinear_to(v2,(48,84))
print("variant q relL2 vs mv_low", rel(up2.transpose(1,0,2,3), mv_low))
# sign: maybe -vrows?
print("variant p neg relL2", rel(-up.transpose(1,0,2,3), mv_low))
