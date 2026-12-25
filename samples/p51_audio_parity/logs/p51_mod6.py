#!/usr/bin/env python3
"""Phase 51: dump mod6 tables from our p13b lib (p6_stage_qkv out_mod6) for blocks and
compare per (chunk, tag) against the gold adaln tables (gold_blocks_adaln.npz)."""
import ctypes, os, sys, numpy as np, json, struct, math

LIB = sys.argv[1]
OUT = "/tmp/xuan-xpu-p51_tmp/mod6.npy"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
S, M = 37, 3
lib = ctypes.CDLL(LIB)
lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_stage_qkv.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = lib.p13b_open(CKPT.encode(), 50, 1)
lib.p6_reset(h, S, M)
# cos/sin from the p51 probe dump (same tables as gold; contents irrelevant for mod6 read-out but upload needs them)
cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
gp = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_packed_h.npy").astype(np.float32)
u = gp.view(np.uint32); bits = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, M, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
qi8 = np.zeros(S * 21504, dtype=np.int8); qscale = np.zeros(S, dtype=np.float32)
qkv = np.zeros(S * 21504, dtype=np.uint16); mod6 = np.zeros(6 * M * 3 * 5376, dtype=np.uint16)
dims = np.zeros(8, dtype=np.int64)
for L in (0, 20, 49):
    r = lib.p6_stage_qkv(h, L, qi8.ctypes.data, qscale.ctypes.data, qkv.ctypes.data, mod6.ctypes.data, dims.ctypes.data)
    print("stage_qkv", L, r, dims)
    np.save(f"/tmp/xuan-xpu-p51_tmp/mod6_L{L}.npy", mod6.copy())
    m = ((mod6.astype(np.uint32) << 16).view(np.float32)).reshape(6, M * 3, 5376)
    for c in range(6):
        print("  chunk", c, "rows(tag) mean", np.round(m[c].reshape(M, 3, 5376).mean(axis=(0, 2)), 4).tolist())
print(lib.p6_last_error())
