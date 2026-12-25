#!/usr/bin/env python3
"""Phase 51 (SAFE re-run): L20 chaos probe with ONE p13b_open handle reused.
The weights are loaded once (~20.3 GiB), then each trial is just p6_upload +
p13b_forward_fp(P13B_LAYER_ONLY=20) on the same handle.
Prints results only; called via the gated runner (single process, timeout 420)."""
import numpy as np, os, ctypes, sys

LIB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
x_gold = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk20.npy")
gold_out = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/l20_out.npy").astype(np.float64)
A = slice(7, 17); V = slice(17, 37)

def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def cos(a, b):
    a = a.reshape(-1).astype(np.float64); b = b.reshape(-1).astype(np.float64)
    return float((a * b).sum() / max(1e-300, np.linalg.norm(a) * np.linalg.norm(b)))
def f32_to_bf16_bits(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)

os.environ["P13B_DUMP_DIR"] = "/tmp/xuan-xpu-p51_tmp/chaos2"
os.environ["P13B_DUMP_STAGES"] = "20"
os.environ["P13B_LAYER_ONLY"] = "20"
os.makedirs("/tmp/xuan-xpu-p51_tmp/chaos2", exist_ok=True)

lib = ctypes.CDLL(LIB); lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = lib.p13b_open(CKPT.encode(), 50, 1)
print("p13b_open h=", h, flush=True)
lib.p6_reset(h, 37, 3)
cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)

def run(bits):
    lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, 3, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
    ov = np.zeros((20, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
    r = lib.p13b_forward_fp(h, vr.ctypes.data, 20, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
    out = ((np.fromfile("/tmp/xuan-xpu-p51_tmp/chaos2/xp13b_layer_20.bf16", dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(37, 5376).astype(np.float64)
    return r, out

bits0 = f32_to_bf16_bits(x_gold)
r, base = run(bits0.copy())
print("base vs gold_out rel all %.5f audio %.5f video %.5f" % (rel(base, gold_out), rel(base[A], gold_out[A]), rel(base[V], gold_out[V])), flush=True)
rng = np.random.default_rng(0)
def flip(bits, rows, n=100):
    b = bits.copy(); flat = b[rows].reshape(-1); idx = rng.choice(flat.size, n, replace=False)
    flat[idx] ^= np.uint16(1); b[rows] = flat.reshape(b[rows].shape); return b
allr = slice(0, 37)
for trial, (label, rows) in enumerate([("flip100-all", allr), ("flip100-audio", slice(7, 17)), ("flip100-video", slice(17, 37)), ("flip10-all", allr)]):
    n = 10 if label.startswith("flip10") else 100
    r, out = run(flip(bits0, rows, n))
    print("%s: vs base rel all %.5f audio %.5f video %.5f | vs gold audio %.5f video %.5f" % (
        label, rel(out, base), rel(out[A], base[A]), rel(out[V], base[V]), rel(out[A], gold_out[A]), rel(out[V], gold_out[V])), flush=True)
print("done", lib.p6_last_error())
