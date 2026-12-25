#!/usr/bin/env python3
"""Phase 51: L17 sensitivity probe (ONE p13b_open handle). Feed gold in_blk17 with
small perturbations and measure the output change (audio vs video). Also feed the
full-probe layer-16 state to see whether it is 'in the basin' of gold's block 17."""
import numpy as np, os, ctypes, sys

LIB = "/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
x_gold = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_in_blk17.npy")
gold_out = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_after_blk17.npy").astype(np.float64)
A = slice(7, 17); V = slice(17, 37)

def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def f32_to_bf16_bits(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def bits_to_f32(b):
    return ((np.asarray(b).astype(np.uint32) << 16).view(np.float32)).reshape(37, 5376).astype(np.float64)

os.environ["P13B_DUMP_DIR"] = "/tmp/xuan-xpu-p51_tmp/chaos17"
os.environ["P13B_DUMP_STAGES"] = "17"
os.environ["P13B_LAYER_ONLY"] = "17"
os.makedirs("/tmp/xuan-xpu-p51_tmp/chaos17", exist_ok=True)
lib = ctypes.CDLL(LIB); lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = lib.p13b_open(CKPT.encode(), 50, 1); print("open", h, flush=True)
lib.p6_reset(h, 37, 3)
cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)
def run(bits):
    lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, 3, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
    ov = np.zeros((20, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
    r = lib.p13b_forward_fp(h, vr.ctypes.data, 20, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
    return r, bits_to_f32(np.fromfile("/tmp/xuan-xpu-p51_tmp/chaos17/xp13b_layer_17.bf16", dtype=np.uint16))
bits0 = f32_to_bf16_bits(x_gold)
r, base = run(bits0.copy())
print("base: vs gold audio %.5f video %.5f" % (rel(base[A], gold_out[A]), rel(base[V], gold_out[V])), flush=True)
rng = np.random.default_rng(1)
def flip(bits, rows, n):
    b = bits.copy(); flat = b[rows].reshape(-1); idx = rng.choice(flat.size, n, replace=False)
    flat[idx] ^= np.uint16(1); b[rows] = flat.reshape(b[rows].shape); return b
for label, rows, n in [("flip1-all", slice(0, 37), 1), ("flip100-audio", slice(7, 17), 100),
                       ("flip100-video", slice(17, 37), 100), ("flip10000-all", slice(0, 37), 10000)]:
    r, out = run(flip(bits0, rows, n))
    print("%s: vs base audio %.5f video %.5f | vs gold audio %.5f" % (label, rel(out[A], base[A]), rel(out[V], base[V]), rel(out[A], gold_out[A])), flush=True)
# field state from the full probe at L16: what does block 17 give on it?
o16 = bits_to_f32(np.fromfile("/tmp/xuan-xpu-p51_tmp/dump_full/xp13b_layer_16.bf16", dtype=np.uint16))
r, out = run(f32_to_bf16_bits(o16))
print("field-state L16 input: vs gold after17 audio %.5f video %.5f" % (rel(out[A], gold_out[A]), rel(out[V], gold_out[V])), flush=True)
print("done", lib.p6_last_error())
