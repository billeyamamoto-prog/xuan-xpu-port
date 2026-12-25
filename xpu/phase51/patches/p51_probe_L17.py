#!/usr/bin/env python3
"""Phase 51: isolated L17 probe: feed gold after_blk19 state (need it; from gold) -> our p13b block 17.
We use p13b_forward_fp with P13B_LAYER_ONLY=17: x uploaded = gold in_blk17 (captured by hook),
dumps xp13b_s17_*.bf16 compare to golddump2/l17_* hooks."""
import ctypes, os, sys, numpy as np

LIB = sys.argv[1]
OUT = "/tmp/xuan-xpu-p51_tmp/isoL17"
os.makedirs(OUT, exist_ok=True)
os.environ["P13B_DUMP_DIR"] = OUT
os.environ["P13B_DUMP_STAGES"] = "17"
os.environ["P13B_LAYER_ONLY"] = "17"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
lib = ctypes.CDLL(LIB); lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = lib.p13b_open(CKPT.encode(), 50, 1); lib.p6_reset(h, 37, 3)
cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
gp = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_in_blk17.npy").astype(np.float32)
u = gp.view(np.uint32); bits = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, 3, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)
ov = np.zeros((17, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
r = lib.p13b_forward_fp(h, vr.ctypes.data, 17, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
print("forward", r, ms, lib.p6_last_error())
