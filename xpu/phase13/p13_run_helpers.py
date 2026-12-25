#!/usr/bin/env python3
"""Phase-13 helpers shared by the probes: ctypes binding of libp6dit (same ABI
as phase 6, unchanged), PackedLayout/mod-segment helpers, embedding helpers.

Original code (Apache-2.0).
"""
import ctypes
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "phase6"), os.path.join(os.getcwd(), "xpu", "phase6")):
    if os.path.exists(os.path.join(_p, "p6_layout.py")):
        sys.path.insert(0, _p)
        break
import p6_layout as L  # noqa: E402

HIDDEN, TEXT_DIM, HEADS, HDIM, INNER, FFN = 5376, 5120, 56, 128, 7168, 14336
VIDEO_OUT, AUDIO_OUT = 96, 32
SHIFT_V, SHIFT_A = 12.0, 3.0
VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP = 0.999, 1.0
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2, "ref_img": 0, "ref_audio": 2}


class P6Lib:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        lib = self.lib
        lib.p6_last_error.restype = ctypes.c_char_p
        lib.p6_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.p6_open.restype = ctypes.c_int
        lib.p6_close.argtypes = [ctypes.c_int]
        lib.p6_reset.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.p6_reset.restype = ctypes.c_int
        lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p6_upload.restype = ctypes.c_int
        lib.p6_embed_batch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p]
        lib.p6_embed_batch.restype = ctypes.c_int
        lib.p6_text_rope.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.p6_text_rope.restype = ctypes.c_int
        lib.p6_forward.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p6_forward.restype = ctypes.c_int
        self.h = -1

    def err(self):
        return self.lib.p6_last_error().decode()

    def open(self, ckpt, nlayers, with_top):
        self.h = self.lib.p6_open(ckpt.encode(), nlayers, 1 if with_top else 0)
        if self.h < 0:
            raise RuntimeError("p6_open failed: " + self.err())

    def reset(self, S, M):
        rc = self.lib.p6_reset(self.h, S, M)
        if rc != 0:
            raise RuntimeError("p6_reset failed: " + self.err())

    def upload(self, x_bf16, seg, M, tvals, cosf, sinf):
        assert x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()
        rc = self.lib.p6_upload(self.h, x_bf16.data_ptr(), seg.ctypes.data, len(seg) // 3, M,
                                tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
        if rc != 0:
            raise RuntimeError("p6_upload failed: " + self.err())

    def embed(self, kind, rows, out_dtype=torch.bfloat16):
        n = rows.shape[0]
        out = torch.empty((n, HIDDEN), dtype=out_dtype)
        ms = ctypes.c_double(0.0)
        rc = self.lib.p6_embed_batch(self.h, ctypes.c_int(kind), rows.contiguous().data_ptr(), n,
                                     out.data_ptr(), ctypes.byref(ms))
        if rc != 0:
            raise RuntimeError("p6_embed_batch failed: " + self.err())
        return out, ms.value

    def text_rope(self, cosf, sinf):
        rc = self.lib.p6_text_rope(self.h, cosf.shape[0], cosf.ctypes.data, sinf.ctypes.data)
        if rc != 0:
            raise RuntimeError("p6_text_rope failed: " + self.err())

    def forward(self, vid_rows, aud_rows):
        vr = np.ascontiguousarray(vid_rows, dtype=np.int32)
        ar = np.ascontiguousarray(aud_rows, dtype=np.int32)
        vo = torch.empty((len(vr), VIDEO_OUT), dtype=torch.float32)
        ao = torch.empty((len(ar), AUDIO_OUT), dtype=torch.float32)
        ms = (ctypes.c_double * 2)()
        rc = self.lib.p6_forward(self.h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar),
                                 vo.data_ptr(), ao.data_ptr(), ms)
        if rc != 0:
            raise RuntimeError("p6_forward failed: " + self.err())
        return vo, ao, ms[0], ms[1]


def patchify_video(latent, patch=(1, 2, 2)):
    b, c, t, h, w = latent.shape
    pt, ph, pw = patch
    x = latent.reshape(b, c, t, pt, h // ph, ph, w // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    x = x.reshape(b, t * (h // ph) * (w // pw), c * pt * ph * pw)
    return x[0]


def unpatchify_video(rows, t, h, w, c=24, patch=(1, 2, 2)):
    pt, ph, pw = patch
    x = rows.reshape(t, h, w, c, pt, ph, pw)
    x = x.permute(3, 4, 0, 1, 5, 2, 6)
    return x.reshape(c, pt * t, ph * h, pw * w).unsqueeze(0).contiguous()


def pack_audio(latent):
    c, ch, t = latent.shape[1], latent.shape[2], latent.shape[3]
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def text_tags_from_file(te_dir, Ltext):
    tf = os.path.join(te_dir, "text_tags.i32")
    if os.path.exists(tf):
        return torch.from_numpy(np.fromfile(tf, dtype=np.int32)).to(torch.int64)
    return torch.ones(Ltext, dtype=torch.int64)


def mod_segments_for(layout, sigma_v, text_tags=None, M_FIXED=None):
    """-> unique_t list (padded to M_FIXED if given), seg (a,b,mod_row) triples."""
    ts = max(float(sigma_v), 1e-6)
    t_v = 1.0 - ts
    t_a = 1.0 - L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
    seg_t = {"text": t_v, "video": t_v, "audio": t_a,
             "cond": max(t_v, VISUAL_COND_TIMESTEP), "cond_audio": max(t_a, AUDIO_COND_TIMESTEP),
             "ref_img": max(t_v, VISUAL_COND_TIMESTEP), "ref_audio": max(t_a, AUDIO_COND_TIMESTEP)}
    used = {t_v, t_a} | {seg_t[kind] for _, _, kind in layout.segments}
    unique_t = sorted(set(round(v, 6) for v in used))
    if M_FIXED is not None and len(unique_t) < M_FIXED:
        unique_t = unique_t + [unique_t[-1]] * (M_FIXED - len(unique_t))
    t_row = {v: i for i, v in enumerate(unique_t)}
    segs = []
    for a, b, kind in layout.segments:
        base = t_row[round(seg_t[kind], 6)] * 3
        if kind == "text" and text_tags is not None:
            tags = text_tags.view(-1).tolist()
            rs = 0
            for i in range(1, b - a + 1):
                if i == b - a or tags[i] != tags[rs]:
                    segs.append((a + rs, a + i, base + int(tags[rs])))
                    rs = i
        else:
            segs.append((a, b, base + SEG_TAG[kind]))
    return unique_t, segs
