#!/usr/bin/env python3
"""Phase-13: run our single-layer path (P6_LAYER_ONLY=L, P5_ATTN=f16) on the
gold's exact input in_blk{L} and dump EVERY intermediate with p6_stage_block
(xp_*.bf16 in --out-dir) to attribute our isolated layer error stage by stage.
The dumps are then compared against the gold's dumps by p13_stage_cmp.py.

Usage: P13_GOLD=... python3 p13_stage_block.py --layer 0 --dit-lib ... \
          --te-dir ... --refs-dir ... --out-dir ...
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p13_run_helpers import P6Lib, mod_segments_for, HIDDEN  # noqa: E402
import p6_layout as L  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def rb(path, shape):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)).view(torch.bfloat16).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit-lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold", default=os.environ.get("P13_GOLD", "/tmp/xuan-xpu-p13/work/gold_all"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out-dir", default="/tmp/xuan-xpu-p13/work/blk0")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    G = a.gold
    Ltext = int(json.load(open(os.path.join(a.te_dir, "cond_meta.json")))["L"])
    tags = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    refs = torch.load(os.path.join(a.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    _, latent_t, audio_t = L.temporal_shape(39)
    layout = L.PackedLayout(Ltext, latent_t, 48, 32, audio_t, refs=refs)
    S = layout.seq_len
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    tcos, tsin = L.rope_cos_sin_text(Ltext, inv)
    tcos = tcos.contiguous().numpy().astype(np.float32)
    tsin = tsin.contiguous().numpy().astype(np.float32)
    ut, segs = mod_segments_for(layout, 1.0, text_tags=tags, M_FIXED=None)
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
    lib = P6Lib(a.dit_lib)
    lib.open(CKPT, 50, True)
    lib.text_rope(tcos, tsin)
    lib.reset(S, len(ut))
    xin = rb(os.path.join(G, f"in_blk{a.layer}.bf16"), (S, HIDDEN))
    lib.upload(xin, seg_np, len(ut), tvals, cosf, sinf)
    os.environ["P6_LAYER_ONLY"] = str(a.layer)
    rc = lib.lib.p6_stage_block(lib.h, a.layer, a.out_dir.encode())
    print("p6_stage_block rc", rc, flush=True)
    del os.environ["P6_LAYER_ONLY"]
    print("dumped:", sorted(os.listdir(a.out_dir)), flush=True)


if __name__ == "__main__":
    main()
