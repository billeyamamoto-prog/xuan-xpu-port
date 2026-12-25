#!/usr/bin/env python3
"""Phase-9 orchestrator (Ref2VA): xuan-XPU DiT sampling with multi-reference
conditioning (reference images / videos / audio) + ComfyUI/torch VAE decode ->
mp4.  p8_run.py + refs (keyframes still supported: refs pack before keyframes).

The T2VA path (no --refs-dir/--first-frame-pt/--last-frame-pt) is unchanged.
Everything runs on the B70 with the owner venv read-only.

Ref2VA contract (ComfyUI MiniMaxH3Model / MiniMaxH3ReferenceToVideo semantics;
see XPU_PORT_PHASE9.md §1):
  * ref blocks (p9_ref.py's ref_blocks.pt: {"kind": image|video|video_audio|audio,
    "latent_t"/"latent_h"/"latent_w", "ref_audio_t", "latent": [1,24,1|vt,h,w],
    "audio_latent": [1,32,2,t]}) pack between text and the targets: PackedLayout
    refs=... ; `ref_img` rows (image + video latents) are video-modality rows at
    t = max(t_v, 0.999) (tag 0), `ref_audio` rows (audio + video soundtrack
    latents) are audio-modality rows at t = max(t_a, 1.0) (tag 2); all are
    cond rows (img_update/audio_update False) -> embedded with the same
    video_patch_proj / audio_patch_proj as target rows after the condition noise
    augmentation:
        video rows: 0.999*patchify(z) + 0.001*randn(rows; Generator(cpu).manual_seed(seed))
        audio rows: 1.0*pack_audio(z)  (AUDIO_COND_TIMESTEP=1.0 => no noise)
    every condition restarts the same RNG stream (Generator(cpu).manual_seed(seed));
  * the target rows are denoised normally; the final layer produces only the
    target video/audio rows (ref rows are not output);
  * the text conditioning is Qwen3-VL on the ref presentation: "<Picture i>: "
    <vision>, "<Audio j>: ", "<Video k>: " "<T.T seconds>" <2-frame vision>...,
    prompt (p9_te.py); vision rows carry token tag 0, text tag 1;
  * the sampler/audio carry is the same official ComfyUI flow as p8_run.

FL2VA contract (ComfyUI MiniMaxH3Model / MiniMaxH3ImageToVideo semantics):
  * the keyframe latents (video VAE encode of the resized image, [1,24,1,H,W])
    enter the packed sequence as `cond` rows right after the text rows
    (PackedLayout keyframes=...), with the target spatial grid and the
    time-axis position origin text_len + FRAME_RESCALE * resolved_frame_index;
  * the cond rows are embedded with the same video_patch_proj as target video
    rows after the condition noise augmentation
        rows = 0.999 * patchify(latent) + 0.001 * randn(rows; Generator(seed))
    (each condition restarts the same RNG stream: Generator("cpu").manual_seed(seed));
  * the cond rows' timestep value is max(t_v, VISUAL_COND_TIMESTEP=0.999): they
    sit at the t=0.999 modulation row of the unique-t table (mod row = t_row*3 +
    0, tag 0 = video modality); text rows follow t_v (tag 1), audio rows t_a
    (tag 2);
  * the target rows are denoised normally (no denoise mask in base FL2VA: the
    keyframes are pure conditioning rows); the final layer produces only the
    target video/audio rows (the cond rows are not in the output lists);
  * the text conditioning is Qwen3-VL on "<Picture k>: " + vision blocks + prompt
    (p8_te.py) — the vision rows carry token tag 0 (video modality).

Pipeline (all on the B70, owner venv read-only):
  1. TE: p8_te.py output (cond.bf16 [L,5120], text_tags) — Qwen3-VL via ComfyUI.
     With keyframes, p8_kf.py supplied the resized images + keyframe latents.
  2. PackedLayout: p6_layout.PackedLayout (original implementation) with keyframes.
  3. DiT: libp6dit.so (ctypes) — the phase-5 50-block XPU kernel + the phase-6
     conditioning path (video/audio patch proj, condition_proj, token_refiner)
     and the final layer, per sampling step.  The sampler loop runs in Python
     with the ComfyUI ModelSamplingAV semantics:
       sigma grid from ModelSamplingDiscreteFlow + simple scheduler (shift 12),
       audio sigma_a = time_shift_sigma(sigma_v, 12, 3), audio variable carried by
       the model forward as audio * sigma_a/sigma_v, audio_scale = shift_v/shift_a,
       res_multistep (or euler).  The sampler variable is the stream's own audio
       latent at sigma_v=1 (official ComfyUI flow; --audio-carry legacy reproduces
       the phase-6/7 convention that scaled the audio noise by audio_scale).
  4. VAE decode: ComfyUI comfy.sd.VAE (owner venv, torch-xpu) video + audio.
  5. mp4 (+wav) via PyAV, preview frames PNG via PIL.

Usage (T2VA, same as phase 6):
  p8_run.py --te-dir te_39f --out-dir OUT --frames 39 --width 512 --height 768 \
            --steps 4 --sampler euler --seed 1 --dit-lib build/libp6dit.so
Usage (Ref2VA: ref blocks from p9_ref.py + TE from p9_te.py):
  p9_run.py --te-dir te_refs --refs-dir refs --out-dir OUT --frames 39 \
            --width 512 --height 768 --steps 4 --sampler euler --seed 1 \
            --dit-lib build/libp6dit.so
Usage (FL2VA: first/last keyframe latents from p8_kf.py):
  p8_run.py --te-dir te_fl2va --out-dir OUT --frames 39 --width 512 --height 768 \
            --steps 4 --sampler euler --seed 1 --dit-lib build/libp6dit.so \
            --first-frame-pt kf_first.pt --last-frame-pt kf_last.pt

SPDX-License-Identifier: Apache-2.0
"""
import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# p6_layout.py (phase-6 PackedLayout, reused): next to us (`../phase6`) or in the
# checked-out xpu tree (`<cwd>/xpu/phase6`, `<script dir>/xpu/phase6`)
for _p in (os.path.join(HERE, "..", "phase6"), os.path.join(os.getcwd(), "xpu", "phase6"),
           os.path.join(HERE, "xpu", "phase6")):
    if os.path.exists(os.path.join(_p, "p6_layout.py")):
        sys.path.insert(0, _p)
        break
import p6_layout as L

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
VIDEO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"
VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
CKPT_FL2VA = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
              "minimax_h3_fl2va_pruned_int8_convrot.safetensors")

HIDDEN, TEXT_DIM, HEADS, HDIM, INNER, FFN = 5376, 5120, 56, 128, 7168, 14336
VIDEO_OUT, AUDIO_OUT = 96, 32
SHIFT_V, SHIFT_A = 12.0, 3.0
VISUAL_COND_TIMESTEP = 0.999   # ComfyUI model.py VISUAL_COND_TIMESTEP (cond row t)
AUDIO_COND_TIMESTEP = 1.0      # ComfyUI model.py AUDIO_COND_TIMESTEP  (cond_audio row t)
# ComfyUI _forward seg_tag: text 1, video 0, audio 2, cond 0, cond_audio 2,
# ref_img 0, ref_audio 2  (mod row = t_row*3 + tag)
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2, "ref_img": 0, "ref_audio": 2}


# ---------------------------------------------------------------------------
# helpers (original; follow the documented H3 contract)
# ---------------------------------------------------------------------------
def patchify_video(latent, patch=(1, 2, 2)):
    """[B,C,T,H,W] -> [T*(H/ph)*(W/pw), C*pt*ph*pw] rows in (t,h,w) order.
    dims after reshape: (n, c, t, r, h, p, w, q) -> rows (n, t, h, w)
    features (c, r, p, q) -> feature index = ((c*pt + r)*ph + p)*pw + q."""
    b, c, t, h, w = latent.shape
    pt, ph, pw = patch
    x = latent.reshape(b, c, t, pt, h // ph, ph, w // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)  # n, t, h, w, c, pt, ph, pw
    x = x.reshape(b, t * (h // ph) * (w // pw), c * pt * ph * pw)
    return x[0]


def unpatchify_video(rows, t, h, w, c=24, patch=(1, 2, 2)):
    """[T*H*W, C*pt*ph*pw] -> [1,C,t*pt,h*ph,w*pw]"""
    pt, ph, pw = patch
    x = rows.reshape(t, h, w, c, pt, ph, pw)
    x = x.permute(3, 4, 0, 1, 5, 2, 6)  # c, pt, t, h, ph, w, pw
    x = x.reshape(c, pt * t, ph * h, pw * w).unsqueeze(0)
    return x.contiguous()


def pack_audio(latent):
    """[1,32,2,T] -> [2*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)"""
    c, ch, t = latent.shape[1], latent.shape[2], latent.shape[3]
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    """[2*T,32] -> [1,32,2,T]"""
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def simple_scheduler_sigmas(steps, shift=SHIFT_V, timesteps=1000):
    """ComfyUI BasicScheduler 'simple' over ModelSamplingDiscreteFlow:
       sigmas[t] = time_snr_shift(shift, (t+1)/timesteps), t=0..999;
       pick sigmas[-(1+int(x*len/steps))] for x in range(steps), append 0.0."""
    ts = torch.arange(1, timesteps + 1, dtype=torch.float64) / timesteps
    sig = L.time_snr_shift(shift, ts)
    ss = len(sig) / steps
    out = [float(sig[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return torch.tensor(out, dtype=torch.float32)


# ---------------------------------------------------------------------------
# ctypes binding of libp6dit.so
# ---------------------------------------------------------------------------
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
        """kind 0: video patch proj (f32 [n,96]); 1: audio patch proj (f32 [n,32]);
        2: condition_proj + token_refiner (bf16 [n,5120]).  Returns bf16 [n,5376]."""
        n = rows.shape[0]
        out = torch.empty((n, HIDDEN), dtype=out_dtype)
        ms = ctypes.c_double(0.0)
        kind_c = ctypes.c_int(kind)
        rc = self.lib.p6_embed_batch(self.h, kind_c, rows.contiguous().data_ptr(), n,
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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--sampler", default="res_multistep", choices=["res_multistep", "euler"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nlayers", type=int, default=50)
    ap.add_argument("--dit-lib", default="/tmp/xuan-xpu-p9/build/libp6dit.so")
    ap.add_argument("--ckpt", default=None, help="default: fl2va ckpt in FL2VA (keyframes, no refs) mode, ref2va ckpt otherwise")
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--checkpoint-x0", action="store_true", help="save x0 preview latents (optional)")
    # ---- FL2VA keyframes (p8_kf.py .pt outputs: {"latent": [1,24,1,H,W], ...}) ----
    ap.add_argument("--first-frame-pt", default=None, help="p8_kf.py output .pt for the first frame (resolved_frame_index=0)")
    ap.add_argument("--last-frame-pt", default=None, help="p8_kf.py output .pt for the last frame (resolved_frame_index=frame_count-1)")
    # ---- Ref2VA reference blocks (p9_ref.py output dir: ref_blocks.pt) ----
    ap.add_argument("--refs-dir", default=None, help="p9_ref.py output dir; the ref blocks (ref_blocks.pt) pack before the targets")
    ap.add_argument("--name", default=None, help="output basename (default xuan_xpu_p9)")
    ap.add_argument("--audio-carry", default="official", choices=["official", "legacy"],
                    help="official = ComfyUI SamplerCustomAdvanced flow (audio variable = noise_a at sigma=1; "
                         "the model forward applies sigma_a/sigma_v); legacy = phase-6/7 p6_run convention (noise_a*audio_scale)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_total0 = time.time()
    timings = {}
    fl2va = bool(args.first_frame_pt or args.last_frame_pt)
    refs_mode = bool(args.refs_dir)
    if args.ckpt is None:
        args.ckpt = CKPT_FL2VA if (fl2va and not refs_mode) else CKPT
    out_name = args.name or "xuan_xpu_p9"

    # ---------------------------------------------------------------
    # 1. TE conditioning + text tags
    # ---------------------------------------------------------------
    cond_meta = json.load(open(os.path.join(args.te_dir, "cond_meta.json")))
    Ltext = int(cond_meta["L"])
    cond = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16)
    cond = cond.reshape(Ltext, TEXT_DIM)
    tf = os.path.join(args.te_dir, "text_tags.i32")
    text_tags = torch.from_numpy(np.fromfile(tf, dtype=np.int32)).to(torch.int64) if os.path.exists(tf) else torch.ones(Ltext, dtype=torch.int64)
    print(f"[orch] TE: L={Ltext} text_dim={cond.shape[1]} tags={text_tags.shape}", flush=True)

    # ---------------------------------------------------------------
    # 2. shapes: (frame_count, latent_t, audio_t)
    # ---------------------------------------------------------------
    frame_count, latent_t, audio_t = L.temporal_shape(args.frames)
    lat_h, lat_w = args.height // 16, args.width // 16
    print(f"[orch] frames={args.frames} -> frame_count(17k+5)={frame_count} latent_t={latent_t} "
          f"audio_t={audio_t} lat_h={lat_h} lat_w={lat_w}", flush=True)

    # ---- FL2VA keyframes (ComfyUI MiniMaxH3ImageToVideo order: first, last) ----
    # each keyframe: {"resolved_frame_index": int, "latent": [1,24,vt,H,W]} (p8_kf.py .pt)
    keyframes = []
    if args.first_frame_pt:
        z = torch.load(args.first_frame_pt, map_location="cpu", weights_only=False)["latent"]
        assert z.ndim == 5 and z.shape[1] == 24 and z.shape[3] == lat_h and z.shape[4] == lat_w, tuple(z.shape)
        keyframes.append({"resolved_frame_index": 0, "latent": z.float()})
    if args.last_frame_pt:
        z = torch.load(args.last_frame_pt, map_location="cpu", weights_only=False)["latent"]
        assert z.ndim == 5 and z.shape[1] == 24 and z.shape[3] == lat_h and z.shape[4] == lat_w, tuple(z.shape)
        keyframes.append({"resolved_frame_index": frame_count - 1, "latent": z.float()})
    print(f"[orch] FL2VA keyframes: {[(k['resolved_frame_index'], tuple(k['latent'].shape)) for k in keyframes]}", flush=True)

    # ---- Ref2VA reference blocks (p9_ref.py: ref_blocks.pt) ----
    # the ComfyUI MiniMaxH3ReferenceToVideo payload: PackedLayout refs=... (ref_img /
    # ref_audio rows between text and the targets).  The blocks carry the video VAE
    # latent ("latent") / audio VAE latent ("audio_latent") encoded by p9_ref.py.
    refs = None
    if refs_mode:
        refs = torch.load(os.path.join(args.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
        print(f"[orch] ref blocks: " + ", ".join(
            f"{r['kind']}:" + (f"vt{r.get('latent_t')}" if r.get('latent') is not None else "")
            + (f" rt{r['ref_audio_t']}" if r.get("ref_audio_t") else "")
            + " " + (str(tuple(r["latent"].shape)) if r.get("latent") is not None else "")
            + (f" audio {tuple(r['audio_latent'].shape)}" if r.get("audio_latent") is not None else "")
            for r in refs), flush=True)

    layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t, keyframes=keyframes or None,
                            refs=refs or None)
    S = layout.seq_len
    print(f"[orch] PackedLayout seq_len={S} segments={layout.segments}", flush=True)
    if S % 16 != 0:
        print(f"[orch] WARNING: S={S} % 16 != 0 -> omni attention sidecar falls back to v1 (slow)", flush=True)

    # RoPE inv_freq from the checkpoint (rope.inv_freq [16], f32)
    from safetensors import safe_open
    with safe_open(args.ckpt, framework="pt", device="cpu") as f:
        inv_freq = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv_freq)
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)
    tcos = tcos.contiguous().numpy().astype(np.float32)
    tsin = tsin.contiguous().numpy().astype(np.float32)

    # segment offsets (t2va: text | audio | video; fl2va: text | cond ... | audio | video)
    seg_of = {k: (a, b) for a, b, k in layout.segments}
    ta, tb = seg_of["text"]
    aa, ab = seg_of["audio"]
    va, vb = seg_of["video"]
    n_video = vb - va
    n_audio = ab - aa
    assert n_video == latent_t * (lat_h // 2) * (lat_w // 2)
    assert n_audio == 2 * audio_t
    cond_segs = [(a, b) for a, b, k in layout.segments if k == "cond"]
    if len(cond_segs) != sum(1 for k in keyframes if k.get("latent") is not None):
        raise RuntimeError(f"keyframe cond segment count mismatch: {layout.segments}")
    # ref rows: video-modality (`ref_img`: ref image/video latents) and audio-modality
    # (`ref_audio`: ref audio latents) segments, in layout order (per block: ref_audio
    # then ref_img for video_audio blocks; see p6_layout / ComfyUI PackedLayout).
    ref_vid_segs = [(a, b) for a, b, k in layout.segments if k == "ref_img"]
    ref_aud_segs = [(a, b) for a, b, k in layout.segments if k == "ref_audio"]
    if refs_mode:
        n_cv = sum(int(r["latent"].shape[2]) * (int(r["latent"].shape[3]) // 2) * (int(r["latent"].shape[4]) // 2)
                   for r in refs if r.get("latent") is not None)
        n_ca = sum(2 * int(r["ref_audio_t"]) for r in refs if int(r.get("ref_audio_t", 0)) > 0)
        if n_cv != sum(b - a for a, b in ref_vid_segs) or n_ca != sum(b - a for a, b in ref_aud_segs):
            raise RuntimeError(f"ref segment count mismatch: {layout.segments} cv={n_cv} ca={n_ca}")
        print(f"[orch] ref segments: ref_img {ref_vid_segs} ({n_cv} rows) ref_audio {ref_aud_segs} ({n_ca} rows)", flush=True)

    # ---------------------------------------------------------------
    # 3. initialize the XPU DiT library
    # ---------------------------------------------------------------
    lib = P6Lib(args.dit_lib)
    t0 = time.time()
    lib.open(args.ckpt, args.nlayers, True)
    timings["dit_load_s"] = time.time() - t0
    print(f"[orch] DiT loaded ({args.nlayers} layers + top): {timings['dit_load_s']:.2f}s", flush=True)
    lib.text_rope(tcos, tsin)

    # ---------------------------------------------------------------
    # 4. embed text condition rows (condition_proj + token_refiner) -> [Ltext,5376] bf16
    # ---------------------------------------------------------------
    t0 = time.time()
    text_emb, ms_txt = lib.embed(2, cond, torch.bfloat16)
    timings["text_refiner_s"] = time.time() - t0
    print(f"[orch] text cond rows [L={Ltext},5376] embedded in {ms_txt:.1f} ms; "
          f"finite={bool(torch.isfinite(text_emb.float()).all())}", flush=True)

    # ---------------------------------------------------------------
    # 4b. FL2VA: embed the keyframe cond rows (video_patch_proj after the
    #     condition noise augmentation, ComfyUI _cond_video_rows):
    #       rows = VISUAL_COND_TIMESTEP * patchify(latent) + (1-VISUAL_COND_TIMESTEP) * noise
    #     noise = randn(rows; Generator("cpu").manual_seed(seed)) — every condition
    #     restarts the same RNG stream.  The cond rows are static over the sampling.
    # ---------------------------------------------------------------
    cond_emb = None
    if keyframes:
        t0 = time.time()
        parts = []
        for kf in keyframes:
            r = patchify_video(kf["latent"]).float()                  # [n_k, 96] f32
            aug = VISUAL_COND_TIMESTEP
            if aug < 1.0:
                g = torch.Generator("cpu").manual_seed(args.seed)
                noise = torch.randn(r.shape, generator=g, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise
            parts.append(r)
        cond_rows = torch.cat(parts, dim=0)
        assert cond_rows.shape[0] == sum(b - a for a, b in cond_segs), (cond_rows.shape, cond_segs)
        cond_emb, ms_kc = lib.embed(0, cond_rows.contiguous(), torch.bfloat16)
        timings["keyframe_embed_s"] = time.time() - t0
        print(f"[orch] keyframe cond rows [{cond_rows.shape[0]},96] -> bf16 [{tuple(cond_emb.shape)}] in {ms_kc:.1f} ms; "
              f"finite={bool(torch.isfinite(cond_emb.float()).all())}", flush=True)

    # ---------------------------------------------------------------
    # 4c. Ref2VA: embed the reference rows (ComfyUI _cond_video_rows /
    #     _cond_audio_rows: every condition restarts the same RNG stream):
    #       video-type rows: 0.999*patchify(latent) + 0.001*randn(rows; Generator(seed))
    #       audio-type rows: 1.0*pack_audio(audio_latent)   (AUDIO_COND_TIMESTEP=1.0)
    #     The concatenation order follows the layout: cond video latents (keyframes
    #     first, then refs in ref order), cond audio latents likewise.  Ref rows are
    #     `img_update`/`audio_update` False -> pure conditioning, static over steps.
    # ---------------------------------------------------------------
    ref_vid_emb = None
    ref_aud_emb = None
    if refs_mode:
        t0 = time.time()
        vid_parts, aud_parts = [], []
        for r in refs:
            if r.get("latent") is not None:
                rr = patchify_video(r["latent"]).float()             # [n_r, 96] f32
                aug = VISUAL_COND_TIMESTEP
                if aug < 1.0:
                    g = torch.Generator("cpu").manual_seed(args.seed)
                    noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
                    rr = aug * rr + (1.0 - aug) * noise
                vid_parts.append(rr)
            if r.get("audio_latent") is not None and int(r.get("ref_audio_t", 0)) > 0:
                rr = pack_audio(r["audio_latent"]).float()           # [2*rt, 32] f32
                aug = AUDIO_COND_TIMESTEP
                if aug < 1.0:
                    g = torch.Generator("cpu").manual_seed(args.seed + 1)   # ComfyUI: seed+1 for audio conds
                    noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
                    rr = aug * rr + (1.0 - aug) * noise
                aud_parts.append(rr)
        if vid_parts:
            rows = torch.cat(vid_parts, dim=0)
            assert rows.shape[0] == sum(b - a for a, b in ref_vid_segs), (rows.shape, ref_vid_segs)
            ref_vid_emb, ms_rv = lib.embed(0, rows.contiguous(), torch.bfloat16)
        if aud_parts:
            rows = torch.cat(aud_parts, dim=0)
            assert rows.shape[0] == sum(b - a for a, b in ref_aud_segs), (rows.shape, ref_aud_segs)
            ref_aud_emb, ms_ra = lib.embed(1, rows.contiguous(), torch.bfloat16)
        timings["ref_embed_s"] = time.time() - t0
        print(f"[orch] ref rows: ref_img [{0 if ref_vid_emb is None else ref_vid_emb.shape[0]},5376] / "
              f"ref_audio [{0 if ref_aud_emb is None else ref_aud_emb.shape[0]},5376] embedded in {timings['ref_embed_s']*1000:.1f} ms; "
              f"finite={bool(torch.isfinite(ref_vid_emb.float()).all()) if ref_vid_emb is not None else True}/"
              f"{bool(torch.isfinite(ref_aud_emb.float()).all()) if ref_aud_emb is not None else True}", flush=True)

    # ---------------------------------------------------------------
    # 5. initial latents (noise) — [1,24,T,H,W] and [1,32,2,T]
    #    ComfyUI SamplerCustomAdvanced: noise = randn(video), randn(audio)
    #    (prepare_noise, per stream) ; latent_image = 0 (empty AV latent) so
    #    process_latent_in is NOT applied (inner_sample skips a zero latent_image):
    #    the sampler's audio variable is the stream's own latent * (sigma_v/sigma_a)
    #    which is noise_a at sigma_v=1 — the model forward applies the carry
    #    (x_audio * sigma_a/sigma_v) itself.  (official)
    #    --audio-carry legacy = phase 6/7 p6_run convention (audio noise x audio_scale;
    #    kept only for reproducing the phase-6/7 T2VA samples).
    # ---------------------------------------------------------------
    gen = torch.Generator("cpu").manual_seed(args.seed)
    noise_v = torch.randn((1, 24, latent_t, lat_h, lat_w), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 32, 2, audio_t), generator=gen, dtype=torch.float32)
    audio_scale = SHIFT_V / SHIFT_A
    x_v = noise_v.clone()
    if args.audio_carry == "official":
        x_a = noise_a.clone()
    else:
        x_a = noise_a.clone() * audio_scale
    print(f"[orch] initial latents: video {tuple(x_v.shape)} audio {tuple(x_a.shape)} "
          f"audio_carry={args.audio_carry} (audio_scale={audio_scale}; x_a rms {x_a.pow(2).mean().sqrt():.4f})", flush=True)

    # ---------------------------------------------------------------
    # 6. per-step: patchify + embed inputs -> packed x [S,5376] bf16
    # ---------------------------------------------------------------
    def embed_packed(vid_lat, aud_lat):
        """vid_lat [1,24,T,H,W]; aud_lat [1,32,2,T] (the model's own audio latent, un-carried).
        -> x [S,5376] bf16.  Segments in PackedLayout order: text | cond... | audio | video."""
        vrows = patchify_video(vid_lat).contiguous().numpy()
        arows = pack_audio(aud_lat).contiguous().numpy()
        ve, msv = lib.embed(0, torch.from_numpy(vrows), torch.bfloat16)
        ae, msa = lib.embed(1, torch.from_numpy(arows), torch.bfloat16)
        x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
        x[ta:tb] = text_emb
        if cond_emb is not None:
            ci = 0
            for a, b in cond_segs:
                x[a:b] = cond_emb[ci:ci + (b - a)]
                ci += b - a
        if ref_vid_emb is not None:
            ci = 0
            for a, b in ref_vid_segs:
                x[a:b] = ref_vid_emb[ci:ci + (b - a)]
                ci += b - a
        if ref_aud_emb is not None:
            ci = 0
            for a, b in ref_aud_segs:
                x[a:b] = ref_aud_emb[ci:ci + (b - a)]
                ci += b - a
        x[aa:ab] = ae
        x[va:vb] = ve
        return x, msv + msa

    def mod_segments_for(sigma_v):
        """-> unique_t list (padded to M), seg (a,b,mod_row) triples for the C lib.
        ComfyUI _forward: seg_t = text t_v, video t_v, audio t_a,
        cond max(t_v, 0.999), cond_audio max(t_a, 1.0); unique_t = sorted({t_v, t_a}
        | {seg_t[k] for the segments the layout actually has})."""
        ts = max(float(sigma_v), 1e-6)
        t_v = 1.0 - ts
        t_a = 1.0 - L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, VISUAL_COND_TIMESTEP), "cond_audio": max(t_a, AUDIO_COND_TIMESTEP),
                 "ref_img": max(t_v, VISUAL_COND_TIMESTEP), "ref_audio": max(t_a, AUDIO_COND_TIMESTEP)}
        used = {t_v, t_a} | {seg_t[kind] for _, _, kind in layout.segments}
        unique_t = sorted(set(round(v, 6) for v in used))
        if len(unique_t) < M_FIXED:   # pad the (M_FIXED = max over steps) unique-t table
            unique_t = unique_t + [unique_t[-1]] * (M_FIXED - len(unique_t))
        t_row = {v: i for i, v in enumerate(unique_t)}
        segs = []
        for a, b, kind in layout.segments:
            base = t_row[round(seg_t[kind], 6)] * 3
            if kind == "text":
                tags = text_tags.view(-1).tolist()
                rs = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[rs]:
                        segs.append((a + rs, a + i, base + int(tags[rs])))
                        rs = i
            else:
                segs.append((a, b, base + SEG_TAG[kind]))
        return unique_t, segs

    # ---------------------------------------------------------------
    # 7. sampler
    # ---------------------------------------------------------------
    sigmas = simple_scheduler_sigmas(args.steps, SHIFT_V)
    # workspace M = the number of unique timesteps of the step with the most
    # (T2VA: 2 (t_v, t_a); FL2VA: 3 (t_v, t_a, 0.999) while t_v < 0.999) — the C lib
    # workspace is sized once; shorter lists are padded with a repeated last row.
    M_FIXED = 2
    used_kinds = {kind for _, _, kind in layout.segments}
    for si in range(len(sigmas) - 1):
        ts = max(float(sigmas[si]), 1e-6)
        tv_ = 1.0 - ts
        ta_ = 1.0 - L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
        vals = {round(tv_, 6), round(ta_, 6)}
        if "cond" in used_kinds or "ref_img" in used_kinds:
            vals.add(round(max(tv_, VISUAL_COND_TIMESTEP), 6))
        if "cond_audio" in used_kinds or "ref_audio" in used_kinds:
            vals.add(round(max(ta_, AUDIO_COND_TIMESTEP), 6))
        M_FIXED = max(M_FIXED, len(vals))
    lib.reset(S, M_FIXED)     # M = number of unique timesteps
    if os.environ.get("P8_DEBUG"):
        print(f"[orch] M_FIXED={M_FIXED}", flush=True)
    print(f"[orch] sampler={args.sampler} steps={args.steps} shift_v={SHIFT_V} shift_a={SHIFT_A} "
          f"audio_scale={audio_scale} sigmas={[round(float(s), 5) for s in sigmas]}", flush=True)

    timings["forward_ms"] = []
    timings["final_ms"] = []
    timings["embed_ms"] = []

    def model_step(x_v_c, x_a_c, sigma_v):
        """One model evaluation at video sigma sigma_v with the sampler's variables
        (official flow: x_a_c is the audio stream's own latent times sigma_v/sigma_a,
        i.e. noise_a at sigma=1).  Returns the packed model_output (flat video
        velocity, flat audio velocity) following MiniMaxH3Model.forward:
          - the model sees audio * (sigma_a/sigma_v)   (carry)
          - raw rows = final layer rows (v [n_video,96], a [n_audio,32])
          - _forward returns -video_out / -audio_out  (negated velocity)
          - model_output audio = (1-scale)*(x_a_c*carry) + (1+(scale-1)*sigma_a)*(-a_raw)
        """
        ts = max(float(sigma_v), 1e-6)
        sigma_a = L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
        carry = sigma_a / ts
        x_v_in = x_v_c
        x_a_model_in = x_a_c * carry
        # embed packed x (text | audio | video)
        xpack, ms_e = embed_packed(x_v_in, x_a_model_in)
        timings["embed_ms"].append(ms_e)
        unique_t, segs = mod_segments_for(ts)
        if os.environ.get("P8_DEBUG"):
            print(f"[orch] step sigma={ts} unique_t={unique_t} M_FIXED={M_FIXED} nsegs={len(segs)}", flush=True)
        seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
        tvals = torch.tensor(unique_t, dtype=torch.float32).numpy().astype(np.float32)
        lib.upload(xpack, seg_np, len(unique_t), tvals, cosf, sinf)
        vrows, arows, mblk, mfin = lib.forward(list(range(va, vb)), list(range(aa, ab)))
        timings["forward_ms"].append(mblk)
        timings["final_ms"].append(mfin)
        # negate (ComfyUI _forward returns negative outputs) and unpack to tensor form
        #   video rows [n_video,96] -> unpatchify -> [1,24,T,H,W]
        #   audio rows [n_audio,32] (channel-major ch*T+t rows) -> unpack -> [1,32,2,T]
        raw_v = -unpatchify_video(vrows, latent_t, lat_h // 2, lat_w // 2, 24)
        raw_a = -unpack_audio(arows)
        # audio carry conversion (the sampler's model_output is d(carried var)/d sigma_v):
        #   out_a = (1-scale)*(x_a_c*carry) + (1 + (scale-1)*sigma_a)*raw_a
        carry_term = (1.0 - audio_scale) * (x_a_c * carry)
        coef = 1.0 + (audio_scale - 1.0) * sigma_a
        out_a = carry_term + coef * raw_a
        # optional parity dump of the first model evaluation (for the gold comparison):
        # P8_DUMP_STEP0=FILE -> torch.save({"x_v": x_v_c, "x_a": x_a_c, "sigma": ts,
        #   "out_v": raw_v, "out_a": out_a, "packed_v": vrows, "packed_a": arows})
        dump = os.environ.get("P9_DUMP_STEP0") or os.environ.get("P8_DUMP_STEP0")
        if dump and not os.path.exists(dump):
            torch.save({"x_v": x_v_c.cpu(), "x_a": x_a_c.cpu(), "sigma": ts,
                        "out_v": raw_v.cpu(), "out_a": out_a.cpu(),
                        "packed_v": torch.from_numpy(np.ascontiguousarray(vrows)).cpu(),
                        "packed_a": torch.from_numpy(np.ascontiguousarray(arows)).cpu()}, dump)
        # optional packed-input dump (all rows: text | cond | ref | audio | video) for
        # layout/embed parity against the gold's _embed_and_pack
        pdump = os.environ.get("P9_DUMP_PACKED")
        if pdump and not os.path.exists(pdump):
            torch.save({"x": xpack.cpu(), "unique_t": unique_t, "segs": segs,
                        "layout_segments": layout.segments}, pdump)
        return raw_v, out_a

    t0 = time.time()
    if args.sampler == "euler":
        for i in range(len(sigmas) - 1):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            mv, ma = model_step(x_v, x_a, sigma)
            # denoised = x - sigma*model_output ; d = (x - denoised)/sigma = model_output
            # ; x += d*(sigma_next - sigma)   (euler: to_d(x, sigma, denoised) = (x-denoised)/sigma)
            x_v = x_v + mv * (sigma_next - sigma)
            x_a = x_a + ma * (sigma_next - sigma)
            print(f"[orch] euler step {i}: sigma {sigma:.5f} -> {sigma_next:.5f} done; "
                  f"x_v rms {x_v.pow(2).mean().sqrt():.4f} x_a rms {x_a.pow(2).mean().sqrt():.4f}", flush=True)
    else:
        # res_multistep (ComfyUI k_diffusion) with eta=0 (no noise addition)
        old_denoised_v = None
        old_denoised_a = None
        old_sigma_down = None
        t_fn = lambda s: -math.log(max(s, 1e-30))
        phi1 = lambda t: math.expm1(t) / t if abs(t) > 1e-12 else 1.0
        phi2 = lambda t: (phi1(t) - 1.0) / t if abs(t) > 1e-12 else 0.5
        for i in range(len(sigmas) - 1):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            mv, ma = model_step(x_v, x_a, sigma)
            # denoised = x - sigma * model_output  (CONST.calculate_denoised)
            den_v = x_v - sigma * mv
            den_a = x_a - sigma * ma
            if old_denoised_v is None or sigma_next == 0.0:
                # Euler branch (sigma_down = sigma_next, eta=0) — also the LAST step
                # (ComfyUI: `if sigma_down == 0 or old_denoised is None`)
                dv_d = (x_v - den_v) / sigma
                da_d = (x_a - den_a) / sigma
                x_v = x_v + dv_d * (sigma_next - sigma)
                x_a = x_a + da_d * (sigma_next - sigma)
            else:
                t = t_fn(sigma); t_old = t_fn(old_sigma_down); t_next = t_fn(sigma_next); t_prev = t_fn(float(sigmas[i - 1]))
                h = t_next - t
                c2 = (t_prev - t_old) / h
                p1 = phi1(-h); p2 = phi2(-h)
                b1 = p1 - p2 / c2 if abs(c2) > 1e-12 else 0.0
                b2 = p2 / c2 if abs(c2) > 1e-12 else 0.0
                x_v = math.exp(-h) * x_v + h * (b1 * den_v + b2 * old_denoised_v)
                x_a = math.exp(-h) * x_a + h * (b1 * den_a + b2 * old_denoised_a)
            old_denoised_v, old_denoised_a = den_v, den_a
            old_sigma_down = sigma_next
            print(f"[orch] res_multistep step {i}: sigma {sigma:.5f} -> {sigma_next:.5f}; "
                  f"x_v rms {x_v.pow(2).mean().sqrt():.4f} x_a rms {x_a.pow(2).mean().sqrt():.4f}", flush=True)
    timings["sampler_s"] = time.time() - t0

    # process_latent_out: the sampler's audio variable / audio_scale (MiniMaxH3.process_latent_out)
    x_a_out = x_a / audio_scale
    print(f"[orch] sampling done in {timings['sampler_s']:.1f}s; final latents video {tuple(x_v.shape)} "
          f"audio {tuple(x_a_out.shape)} finite={bool(torch.isfinite(x_v).all())}/{bool(torch.isfinite(x_a_out).all())}", flush=True)

    torch.save({"video_latent": x_v.cpu(), "audio_latent": x_a_out.cpu()},
               os.path.join(args.out_dir, "final_latents.pt"))
    timings["total_before_vae_s"] = time.time() - t_total0
    print(f"[orch] DiT part: {timings['total_before_vae_s']:.1f}s  (load {timings['dit_load_s']:.1f}s, "
          f"text_refiner {timings['text_refiner_s']:.2f}s, sampler {timings['sampler_s']:.1f}s; "
          f"forward ms {[round(x,1) for x in timings['forward_ms']]} final ms {[round(x,1) for x in timings['final_ms']]})", flush=True)

    # ---------------------------------------------------------------
    # 8. VAE decode (ComfyUI owner venv, torch-xpu)
    # ---------------------------------------------------------------
    if args.skip_vae:
        json.dump(timings, open(os.path.join(args.out_dir, "timings.json"), "w"), indent=1)
        print("[orch] --skip-vae: stopping after latents")
        return

    sys.path.insert(0, VENDOR)
    import comfy.sd
    import comfy.utils
    import comfy.model_management as mm

    print("[orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...", flush=True)
    t0 = time.time()
    vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)
    vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)
    timings["video_vae_load_s"] = time.time() - t0
    print(f"[orch] video VAE loaded {timings['video_vae_load_s']:.1f}s", flush=True)

    t0 = time.time()
    with torch.no_grad():
        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)
        frames = vvae.decode(vlat)
    timings["video_vae_decode_s"] = time.time() - t0
    print(f"[orch] video decoded {timings['video_vae_decode_s']:.1f}s shape={tuple(frames.shape)} "
          f"range=[{frames.min():.3f},{frames.max():.3f}]", flush=True)
    # frames: [B, T, H, W, 3] in [0,1] (process_output clamps) — save as uint8
    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    if fr.ndim == 5:
        fr = fr[0]
    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())
    # preview PNGs (PIL if available)
    try:
        from PIL import Image
        for idx in (0, fr.shape[0] // 2, fr.shape[0] - 1):
            Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))
    except Exception as e:
        print("[orch] PIL preview skipped:", e)

    # ---------------------------------------------------------------
    # 9. audio VAE decode (if enabled)
    # ---------------------------------------------------------------
    audio_wav = None
    try:
        print("[orch] loading audio VAE (fp32, ComfyUI) ...", flush=True)
        t0 = time.time()
        asd, amd = comfy.utils.load_torch_file(AUDIO_VAE, safe_load=True, return_metadata=True)
        avae = comfy.sd.VAE(sd=asd, metadata=amd, device=mm.vae_device(), dtype=torch.float32)
        timings["audio_vae_load_s"] = time.time() - t0
        t0 = time.time()
        with torch.no_grad():
            alat = x_a_out.to(device=mm.vae_device(), dtype=torch.float32)
            audio_out = avae.decode(alat)
        timings["audio_vae_decode_s"] = time.time() - t0
        print(f"[orch] audio decoded {timings['audio_vae_decode_s']:.1f}s shape={tuple(audio_out.shape)}", flush=True)
        audio_wav = audio_out.detach().cpu().float()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[orch] audio VAE decode failed:", e, flush=True)

    # ---------------------------------------------------------------
    # 10. mux mp4 (PyAV) + wav
    # ---------------------------------------------------------------
    import av
    fps = 24
    out_mp4 = os.path.join(args.out_dir, out_name + ".mp4")
    shape = fr.shape
    container = av.open(out_mp4, mode="w")
    vstream = container.add_stream("libx264", rate=fps)
    vstream.width = shape[2]
    vstream.height = shape[1]
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"crf": "20", "preset": "fast"}
    astream = None
    if audio_wav is not None:
        sr = 32000
        astream = container.add_stream("aac", rate=sr)
        astream.layout = "stereo"
    for i in range(shape[0]):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[i].numpy()), format="rgb24")
        for pkt in vstream.encode(frame):
            container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)
    if audio_wav is not None:
        # audio_out: [B, L, 2] (samples x channels) -> interleaved s16 stereo
        a = audio_wav[0].float().clamp(-1, 1)            # [L, 2]
        if a.ndim == 1:
            a = a[:, None]
        pcm = (a.numpy() * 32767).astype(np.int16)
        layout = "stereo" if a.shape[-1] == 2 else "mono"
        # packed s16 stereo: one row of interleaved samples (PyAV packed ndarray layout)
        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)
        af.sample_rate = sr
        af.pts = 0
        for pkt in astream.encode(af):
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    container.close()
    timings["total_s"] = time.time() - t_total0
    print(f"[orch] wrote {out_mp4} ({os.path.getsize(out_mp4)/1e6:.2f} MB) in total {timings['total_s']:.1f}s", flush=True)
    # wav
    if audio_wav is not None:
        import wave
        a = audio_wav[0].float().clamp(-1, 1)
        pcm = (a.numpy() * 32767).astype(np.int16)
        with wave.open(os.path.join(args.out_dir, out_name + ".wav"), "wb") as w:
            w.setnchannels(pcm.shape[-1] if pcm.ndim > 1 else 1)
            w.setsampwidth(2)
            w.setframerate(32000)
            w.writeframes(pcm.tobytes())
    json.dump(timings, open(os.path.join(args.out_dir, "timings.json"), "w"), indent=1)
    print("[orch] timings:", json.dumps(timings), flush=True)


if __name__ == "__main__":
    main()
