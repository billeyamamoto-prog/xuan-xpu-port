#!/usr/bin/env python3
"""Phase-13: isolated per-layer parity probe against the gold dumps (all 50
layers).  Runs the XPU single-layer path (P6_LAYER_ONLY=L: ours int8 convrot
GEMM + f16 attention + fused prologue) on the gold's exact input state
(gold_all/in_blk{L}) and compares with the gold's output (after_blk{L}).

Also dumps our layer-0 intermediates for stage-by-stage comparison.

Usage:
  P13_GOLD=/tmp/xuan-xpu-p13/work/gold_all python3 p13_probe_iso.py \
     --dit-lib /tmp/xuan-xpu-p13/build/libp13dit.so \
     --te-dir .../te_refs --refs-dir .../refs --out iso.json
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p13_run_helpers import P6Lib, mod_segments_for, HIDDEN, TEXT_DIM  # noqa: E402
import p6_layout as L  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def load_bf16(path, shape):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)).view(torch.bfloat16).reshape(shape)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit-lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold", default=os.environ.get("P13_GOLD", "/tmp/xuan-xpu-p13/work/gold_all"))
    ap.add_argument("--layers", default="0,1,2,3,5,10,20,30,35,40,45,48,49")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    want = []
    for tok in args.layers.split(","):
        if "-" in tok:
            a, b = tok.split("-"); want += list(range(int(a), int(b) + 1))
        else:
            want.append(int(tok))

    G = args.gold
    cond_meta = json.load(open(os.path.join(args.te_dir, "cond_meta.json")))
    Ltext = int(cond_meta["L"])
    text_tags = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    refs = torch.load(os.path.join(args.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    _, latent_t, audio_t = L.temporal_shape(39)
    lat_h, lat_w = 768 // 16, 512 // 16
    layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t, refs=refs)
    S = layout.seq_len
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv_freq = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv_freq)
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)
    tcos = tcos.contiguous().numpy().astype(np.float32)
    tsin = tsin.contiguous().numpy().astype(np.float32)

    unique_t, segs = mod_segments_for(layout, sigma_v=1.0, text_tags=text_tags, M_FIXED=None)
    M_FIXED = len(unique_t)   # step0: [0.0, 0.999, 1.0] for M=3 vs ours M_FIXED 4? derive from gold meta
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    print(f"[iso] S={S} M={M_FIXED} unique_t={unique_t} nsegs={len(segs)}", flush=True)

    lib = P6Lib(args.dit_lib)
    lib.open(CKPT, 50, True)
    lib.text_rope(tcos, tsin)
    lib.reset(S, M_FIXED)
    tvals = torch.tensor(unique_t, dtype=torch.float32).numpy().astype(np.float32)

    res = {}
    dumpdir = None
    for Lidx in want:
        xin = load_bf16(os.path.join(G, f"in_blk{Lidx}.bf16"), (S, HIDDEN))
        xout = load_bf16(os.path.join(G, f"after_blk{Lidx}.bf16"), (S, HIDDEN))
        lib.upload(xin, seg_np, M_FIXED, tvals, cosf, sinf)
        os.environ["P6_LAYER_ONLY"] = str(Lidx)
        dumpdir = tempfile.mkdtemp(prefix="p13iso_")
        os.environ["P6_DUMP_DIR"] = dumpdir
        os.environ["P6_DUMP_LAYERS"] = str(Lidx)
        lib.forward([], [])
        y = torch.from_numpy(np.fromfile(os.path.join(dumpdir, f"xp6_layer_{Lidx}.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(S, HIDDEN)
        r = rel(y, xout)
        res[Lidx] = {"relL2": r, "rms_ours": float(y.float().pow(2).mean().sqrt()), "rms_gold": float(xout.float().pow(2).mean().sqrt())}
        print(f"[iso] L{Lidx}: relL2 {r:.4e}  ours rms {res[Lidx]['rms_ours']:.2f} gold {res[Lidx]['rms_gold']:.2f}", flush=True)
        del os.environ["P6_LAYER_ONLY"]
        shutil.rmtree(dumpdir, ignore_errors=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
