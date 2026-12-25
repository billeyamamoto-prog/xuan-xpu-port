#!/usr/bin/env python3
"""Phase-13b: probe the full-precision (gold-operator) path on the XPU.

  * dumps our dequantised+un-rotated bf16 weight of layer 0 (qkv) and compares
    it with torch's dequantize_int8_convrot_weight on the CPU
  * runs our bf16 GEMM on the gold's attn_module_in (bf16) and compares with
    the gold's qkv_blk0 (bf16)
  * runs the same GEMM for out_proj on the gold's attn module out
  * reports timings (dequant+unrotate, bf16 GEMM)

Usage: p13b_probe_gemm.py --lib /tmp/xuan-xpu-p13b/build/libp13bdit.so \
         --te-dir .../te_refs --refs-dir .../refs --gold-dir gold_all
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p13_run_helpers import P6Lib, mod_segments_for, HIDDEN, INNER  # noqa: E402
import p6_layout as L  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376


def rb(path, sh):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


class P13bLib(P6Lib):
    def __init__(self, path):
        super().__init__(path)
        lib = self.lib
        lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.p13b_open.restype = ctypes.c_int
        lib.p13b_close.argtypes = [ctypes.c_int]
        lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p13b_forward_fp.restype = ctypes.c_int
        lib.p13b_dump_fp_weight.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        lib.p13b_dump_fp_weight.restype = ctypes.c_int
        lib.p13b_gemm_fp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                     ctypes.c_int64, ctypes.c_void_p]
        lib.p13b_gemm_fp.restype = ctypes.c_int

    def open_fp(self, ckpt, nlayers, with_top):
        self.h = self.lib.p13b_open(ckpt.encode(), nlayers, 1 if with_top else 0)
        if self.h < 0:
            raise RuntimeError("p13b_open failed: " + self.err())

    def gemm_fp(self, L, which, x_bf16, N):
        M = x_bf16.shape[0]
        xb = np.ascontiguousarray(x_bf16.to(torch.bfloat16).contiguous().view(torch.uint16).numpy())
        out = torch.empty((M, N), dtype=torch.bfloat16)
        rc = self.lib.p13b_gemm_fp(self.h, L, which, xb.ctypes.data, M, out.data_ptr())
        if rc != 0:
            raise RuntimeError("p13b_gemm_fp failed rc=%d %s" % (rc, self.err()))
        return out

    def dump_fp_weight(self, L, which, path):
        rc = self.lib.p13b_dump_fp_weight(self.h, L, which, path.encode())
        if rc != 0:
            raise RuntimeError("p13b_dump_fp_weight failed rc=%d" % rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True, help="gold_all dir (qkv_blk0 etc)")
    ap.add_argument("--adaln-dir", default=None, help="adaln_gold dir (L0_attn_module_in etc); default = gold-dir")
    ap.add_argument("--dump-weight", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = a.gold_dir
    A = a.adaln_dir or a.gold_dir
    res = {}

    lib = P13bLib(a.lib)
    t0 = time.time()
    lib.open_fp(CKPT, 1, True)   # only layer 0 for the probe
    print("[probe] lib opened in %.1fs" % (time.time() - t0), flush=True)

    # ---- 1) dequantised+unrotated weight vs torch reference ----
    wp = a.dump_weight or "/tmp/xuan-xpu-p13b/work/fp_wqkv_L0.bf16"
    lib.dump_fp_weight(0, 0, wp)
    w_ours = rb(wp, (21504, H)).float()
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    from safetensors import safe_open
    sys.path.insert(0, "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages")
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        wi = f.get_tensor("blocks.0.attn.qkv_proj.weight")
        ws = f.get_tensor("blocks.0.attn.qkv_proj.weight_scale").float().reshape(-1)
    h = _build_hadamard(256, "cpu", torch.float32)
    wref = ((wi.float() * ws[:, None]).reshape(21504, -1, 256) @ h.T).reshape(21504, H).to(torch.bfloat16).float()
    res["weight_dequant_unrotate_vs_torch"] = rel(w_ours, wref)
    res["weight_eq_frac"] = float((w_ours.to(torch.bfloat16) == wref.to(torch.bfloat16)).float().mean())
    print("[probe] dequant+unrotate weight vs torch: rel %.4e  eq %.5f" % (
        res["weight_dequant_unrotate_vs_torch"], res["weight_eq_frac"]), flush=True)

    # ---- 2) bf16 GEMM on gold attn_module_in vs gold qkv ----
    attin = rb(os.path.join(A, "L0_attn_module_in.bf16"), (S, H))
    qkv_g = rb(os.path.join(G, "qkv_blk0.bf16"), (S, 21504)).float()
    t0 = time.time()
    out = lib.gemm_fp(0, 0, attin, 21504)
    ms = (time.time() - t0) * 1000
    res["gemm_qkv_vs_gold"] = rel(out.float(), qkv_g)
    res["gemm_qkv_eq_frac"] = float((out == qkv_g.to(torch.bfloat16)).float().mean())
    res["gemm_ms"] = ms
    print("[probe] bf16 gemm(attin) vs gold qkv: rel %.4e  eq %.5f  %.1f ms" % (
        res["gemm_qkv_vs_gold"], res["gemm_qkv_eq_frac"], ms), flush=True)
    res["old_int8_qkv_vs_gold"] = 6.3230e-3

    # ---- 3) out_proj: our bf16 GEMM on the gold's attn module output (from the old run? not dumped now) ----
    # the gold attn module output L0_attn_module_out from adaln_gold
    aout_p = os.path.join(A, "L0_attn_module_out.bf16")
    if os.path.exists(aout_p):
        aout = rb(aout_p, (S, INNER))
        oproj_g = torch.from_numpy(np.fromfile(os.path.join(G, "oproj_out_blk0.f32"), dtype=np.float32)).reshape(S, H)
        t0 = time.time()
        out2 = lib.gemm_fp(0, 1, aout.reshape(-1, INNER), H)
        res["gemm_oproj_vs_gold"] = rel(out2.float(), oproj_g)
        res["gemm_oproj_ms"] = (time.time() - t0) * 1000
        print("[probe] bf16 gemm(attn_out) vs gold oproj_out: rel %.4e  %.1f ms" % (
            res["gemm_oproj_vs_gold"], res["gemm_oproj_ms"]), flush=True)

    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
