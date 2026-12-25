#!/usr/bin/env python3
"""Phase-82: p10_reset ws-size probe (no forward): shows which chunk the reset
picked (ws 4,180.3 MiB = chunk 16384 + alias; 2,808.2 = chunk 8192).
usage: P11_ATTN_MICRO=... [P11_ATTN_MICRO_CHUNK=...] python3 p82_ws_probe.py <lib>  (S=37740, M=2, chunk_rows=0 = full-cell sizing)"""
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.p10_open.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]; lib.p10_open.restype=ctypes.c_int
lib.p10_reset.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]; lib.p10_reset.restype=ctypes.c_int
lib.p10_mem_info.argtypes=[ctypes.c_int,ctypes.c_void_p]
lib.p10_close.argtypes=[ctypes.c_int]
lib.p10_last_error.restype=ctypes.c_char_p
CK=b"/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
h=lib.p10_open(CK, 50, 1)
print("open", h, lib.p10_last_error(), flush=True)
rc=lib.p10_reset(h, 37740, 2, 0); mi=(ctypes.c_longlong*3)(); lib.p10_mem_info(h,mi)
print("reset rc", rc, "mem MiB", [round(v/2**20,1) for v in mi], flush=True)
lib.p10_close(h)
