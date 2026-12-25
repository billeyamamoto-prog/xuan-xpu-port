#!/usr/bin/env python3
"""Phase 51: chaos experiment for L20. Take gold in_blk20 (TRUE gold state at block-20 input),
run gold block 20 through our p13b isolated with tiny perturbations of the input (bf16 1-ULP noise
on a handful of rows / all rows) and observe the audio-vs-video output deviation.
If a 1-ULP input perturbation already produces ~0.05 audio vs ~0.005 video then the L20
amplification is purely bf16 chaos (gold operator is chaotic for audio rows), not a bug."""
import numpy as np, subprocess, os, ctypes, sys

LIB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
x_gold = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk20.npy")  # gold s20 input [37,5376]
gold_out = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/l20_out.npy").astype(np.float64)
A = slice(7, 17); V = slice(17, 37)

def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))

def f32_to_bf16_bits(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def run_iso(bits, outdir):
    os.environ["P13B_DUMP_DIR"] = outdir
    os.environ["P13B_DUMP_STAGES"] = "20"
    os.environ["P13B_LAYER_ONLY"] = "20"
    os.makedirs(outdir, exist_ok=True)
    lib = ctypes.CDLL(LIB); lib.p6_last_error.restype = ctypes.c_char_p
    lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
    lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.p6_reset.argtypes = [ctypes.c_int] * 3
    lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_close.argtypes = [ctypes.c_int]
    h = lib.p13b_open(CKPT.encode(), 50, 1); lib.p6_reset(h, 37, 3)
    cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
    seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
    tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
    lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, 3, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
    vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)
    ov = np.zeros((20, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
    r = lib.p13b_forward_fp(h, vr.ctypes.data, 20, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
    lib.p13b_close(h)
    out = ((np.fromfile(outdir + "/xp13b_layer_20.bf16", dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(37, 5376).astype(np.float64)
    return r, out

bits0 = f32_to_bf16_bits(x_gold)
r, base = run_iso(bits0.copy(), "/tmp/xuan-xpu-p51_tmp/chaos/base")
print("base vs gold_out rel all %.5f audio %.5f video %.5f" % (rel(base, gold_out), rel(base[A], gold_out[A]), rel(base[V], gold_out[V])))

rng = np.random.default_rng(0)
# 1) tiny perturbation: flip LSB of 100 random elements in whole matrix
for trial in range(3):
    b = bits0.copy().reshape(-1)
    idx = rng.choice(b.size, 100, replace=False)
    b[idx] = (b[idx] ^ np.uint16(1))
    r, out = run_iso(b.reshape(37, 5376), f"/tmp/xuan-xpu-p51_tmp/chaos/t{trial}")
    print("flip100 trial%d: vs base rel all %.5f audio %.5f video %.5f (vs gold audio %.4f)" % (trial, rel(out, base), rel(out[A], base[A]), rel(out[V], base[V]), rel(out[A], gold_out[A])))
# 2) perturb only audio rows
b = bits0.copy(); flat = b[7:17].reshape(-1); idx = rng.choice(flat.size, 100, replace=False); flat[idx] ^= np.uint16(1); b[7:17] = flat.reshape(10, 5376)
r, out = run_iso(b, "/tmp/xuan-xpu-p51_tmp/chaos/audio100")
print("flip100 audio-rows: vs base audio rel %.5f video %.5f" % (rel(out[A], base[A]), rel(out[V], base[V])))
# 3) perturb only video rows
b = bits0.copy(); flat = b[17:37].reshape(-1); idx = rng.choice(flat.size, 100, replace=False); flat[idx] ^= np.uint16(1); b[17:37] = flat.reshape(20, 5376)
r, out = run_iso(b, "/tmp/xuan-xpu-p51_tmp/chaos/video100")
print("flip100 video-rows: vs base audio rel %.5f video %.5f" % (rel(out[A], base[A]), rel(out[V], base[V])))
