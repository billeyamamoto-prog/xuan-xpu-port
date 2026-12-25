#!/usr/bin/env python3
"""Phase-10 test runner (B70): dense (libp6dit.so) or chunked (libp10dit.so)
forward on the synthetic packed inputs made by make_inputs.py; dumps output
rows and timings.  ONE handle per process is opened (the two modes must run in
separate processes; never load both libs in the same process).

Usage:
  p10_run.py dense  <input_dir> <out_dir> [nlayers]
  p10_run.py chunk  <input_dir> <out_dir> [nlayers] [chunk_rows]
SPDX-License-Identifier: Apache-2.0
"""
import ctypes, json, os, sys, time
import numpy as np

BUILD = os.environ.get("P10_BUILD", "/tmp/xuan-xpu-p10/build")
CK = b"/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"


def load(inp):
    meta = json.load(open(os.path.join(inp, "meta.json")))
    S = meta["S"]; M = meta["M"]
    x = np.load(os.path.join(inp, "x.bf16.npy")).reshape(S, 5376)
    seg = np.fromfile(os.path.join(inp, "seg.i32"), dtype=np.int32)
    tvals = np.fromfile(os.path.join(inp, "tvals.f32"), dtype=np.float32)
    cos = np.fromfile(os.path.join(inp, "cos.f32"), dtype=np.float32)
    sin = np.fromfile(os.path.join(inp, "sin.f32"), dtype=np.float32)
    vr = np.arange(meta["va"], meta["vb"], dtype=np.int32)
    ar = np.arange(meta["aa"], meta["ab"], dtype=np.int32)
    return meta, x, seg, tvals, cos, sin, vr, ar


def main():
    mode = sys.argv[1]; inp = sys.argv[2]; outd = sys.argv[3]
    nlayers = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    os.makedirs(outd, exist_ok=True)
    meta, x, seg, tvals, cos, sin, vr, ar = load(inp)
    S = meta["S"]; M = meta["M"]
    vo = np.zeros((len(vr), 96), dtype=np.float32); ao = np.zeros((len(ar), 32), dtype=np.float32)
    if mode == "dense":
        lib = ctypes.CDLL(os.path.join(BUILD, "libp6dit.so"))
        lib.p6_last_error.restype = ctypes.c_char_p
        lib.p6_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p6_open.restype = ctypes.c_int
        lib.p6_reset.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]; lib.p6_reset.restype = ctypes.c_int
        lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; lib.p6_upload.restype = ctypes.c_int
        lib.p6_forward.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; lib.p6_forward.restype = ctypes.c_int
        t = time.time(); h = lib.p6_open(CK, nlayers, 1); print("p6 open", h, round(time.time() - t, 2), lib.p6_last_error(), flush=True)
        t = time.time(); rc = lib.p6_reset(h, S, M); print("p6 reset rc", rc, round(time.time() - t, 3), lib.p6_last_error(), flush=True)
        rc = lib.p6_upload(h, x.ctypes.data, seg.ctypes.data, len(seg) // 3, M, tvals.ctypes.data, cos.ctypes.data, sin.ctypes.data)
        print("p6 upload rc", rc, lib.p6_last_error(), flush=True)
        ms = (ctypes.c_double * 2)()
        t = time.time(); rc = lib.p6_forward(h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar), vo.ctypes.data, ao.ctypes.data, ms)
        print("p6 forward rc", rc, "wall", round(time.time() - t, 2), "blocks_ms", round(ms[0], 1), "final_ms", round(ms[1], 2), lib.p6_last_error(), flush=True)
        lib.p6_close(h)
        tim = {"blocks_ms": ms[0], "final_ms": ms[1]}
    elif mode == "chunk":
        lib = ctypes.CDLL(os.path.join(BUILD, os.environ.get("P10_LIB", "libp10dit.so")))
        lib.p10_last_error.restype = ctypes.c_char_p
        lib.p10_omni_error.restype = ctypes.c_char_p
        lib.p10_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p10_open.restype = ctypes.c_int
        lib.p10_reset.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]; lib.p10_reset.restype = ctypes.c_int
        lib.p10_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; lib.p10_upload.restype = ctypes.c_int
        lib.p10_forward.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; lib.p10_forward.restype = ctypes.c_int
        lib.p10_mem_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.p10_close.argtypes = [ctypes.c_int]
        t = time.time(); h = lib.p10_open(CK, nlayers, 1); print("p10 open", h, round(time.time() - t, 2), lib.p10_last_error(), lib.p10_omni_error(), flush=True)
        t = time.time(); rc = lib.p10_reset(h, S, M, chunk); print("p10 reset rc", rc, round(time.time() - t, 3), lib.p10_last_error(), flush=True)
        rc = lib.p10_upload(h, x.ctypes.data, seg.ctypes.data, len(seg) // 3, M, tvals.ctypes.data, cos.ctypes.data, sin.ctypes.data)
        print("p10 upload rc", rc, lib.p10_last_error(), flush=True)
        mi = (ctypes.c_longlong * 3)(); lib.p10_mem_info(h, mi)
        print("mem info weights/ws/total MiB", round(mi[0] / 2**20, 1), round(mi[1] / 2**20, 1), round(mi[2] / 2**20, 1), flush=True)
        ms = (ctypes.c_double * 7)()
        t = time.time(); rc = lib.p10_forward(h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar), vo.ctypes.data, ao.ctypes.data, ms)
        print("p10 forward rc", rc, "wall", round(time.time() - t, 2), "blocks_ms", round(ms[0], 1), "final_ms", round(ms[1], 2),
              "attn_ms", round(ms[2], 1), "kv_ms", round(ms[3], 1), "mlp_ms", round(ms[4], 1),
              "spark_ms", round(ms[5], 1), "spark_kv_ms", round(ms[6], 1), lib.p10_last_error(), flush=True)
        lib.p10_close(h)
        tim = {"blocks_ms": ms[0], "final_ms": ms[1], "attn_ms": ms[2], "kv_ms": ms[3], "mlp_ms": ms[4], "spark_ms": ms[5], "spark_kv_ms": ms[6], "mem": [mi[0], mi[1], mi[2]]}
    else:
        raise SystemExit("mode must be dense|chunk")
    fin = bool(np.isfinite(vo).all()) and bool(np.isfinite(ao).all())
    print("finite v/a", fin, "absmax", float(np.abs(vo).max()), float(np.abs(ao).max()),
          "rms", float(np.sqrt((vo.astype(np.float64) ** 2).mean())), float(np.sqrt((ao.astype(np.float64) ** 2).mean())), flush=True)
    vo.tofile(os.path.join(outd, "video.f32")); ao.tofile(os.path.join(outd, "audio.f32"))
    json.dump(tim, open(os.path.join(outd, "tim.json"), "w"), indent=1)
    print("done", flush=True)


main()
