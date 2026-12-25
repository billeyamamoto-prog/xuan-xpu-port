# p14_make_input.py — write synced synthetic input .bin (same synth_pixels as p14_gold) for the driver.
import sys, numpy as np
sys.path.insert(0, "/tmp/xuan-xpu-p34/work")
mode = sys.argv[1]; t, h, w, seed = map(int, sys.argv[2:6]); out = sys.argv[6]
g = np.random.default_rng(seed)
yy, xx = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
tt = np.linspace(0, 1, t, dtype=np.float32)
arr = np.zeros((1, 3, t, h, w), dtype=np.float32)
base = g.uniform(-1, 1, size=(3, 6)).astype(np.float32)
for f in range(t):
    img = np.zeros((3, h, w), np.float32)
    for c in range(3):
        ph = base[c, 0] * 3 + tt[f] * 2.0 * (1 + (c == 1))
        img[c] += base[c, 1] * np.sin(3.1 * xx + ph) * np.cos(2.3 * yy + base[c, 2])
        img[c] += base[c, 3] * 0.5 * np.sin(11 * xx + 7 * yy + 5 * tt[f] + c)
        img[c] += base[c, 4] * 0.25 * np.cos(23 * xx - 17 * yy + base[c, 5])
    img = img + g.normal(0, 0.12, size=(3, h, w)).astype(np.float32)
    r0, r1 = int(h * 0.30 + 7 * tt[f]), int(h * 0.42 + 7 * tt[f])
    c0, c1 = int(w * 0.55), int(w * 0.70)
    img[:, r0:r1, c0:c1] = np.array([0.8, -0.4, 0.3], np.float32)[:, None, None]
    arr[0, :, f] = img
arr = np.clip(arr, -1, 1)
a = arr[0]  # [3,T,H,W]
if mode == "norm":  # ImageNet-normalized (for direct mode)
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None, None]
    a = ((a + 1.0) * 0.5 - mean) / std
np.ascontiguousarray(a.astype(np.float32)).tofile(out)
print("wrote", out, a.shape)
