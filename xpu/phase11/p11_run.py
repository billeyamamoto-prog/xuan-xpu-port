#!/usr/bin/env python3
"""Phase-11 orchestrator: T2VA end-to-end with the chunked long-sequence DiT.

p8_run.py's sampler / VAE decode / mux pipeline, but the DiT library is the
phase-10 long-sequence chunked libp10dit.so (p10_* C ABI: p10_open/reset/
upload/embed_batch/text_rope/forward/close/mem_info).  Used for the full
1344x768 124f (packed S=38,710) sample: the dense p6 path is not viable at
that S (its workspace + p7 f16 attention scratch would exceed the board), the
chunked path is bit-exact vs dense (phase-10 parity) and needs ~23 GiB peak.

One p10 handle per process (p10_open = one p6_open internally; never open two
handles in one process).

Differences vs p8_run.py:
  * P10Lib wrapper: p10_* ABI, p10_reset(S, M, chunk_rows), p10_forward has
    ms[0..4] = blocks / final / attention / kv / mlp; p10_mem_info.
  * --chunk N: chunk rows for p10_reset (default 0 = the library's default;
    for S=38,710 the measured sweet spot is 4096-8192; 8192 is faster, 4096
    uses ~0.7 GiB less VRAM).
  * timing extras: DiT open, reset/ws alloc, per-step embed/upload/forward
    (blocks/final/attn/kv/mlp), sampler, video/audio VAE, mux, total.
  * p10 tuning env knobs (documented in XPU_PORT_PHASE10.md): P10_VSCALE
    (2^-3 default; 2^-12 for S>=96k), P10_ATTN_VARIANT.

Everything else (PackedLayout, RoPE, text refiner, the sampler flow, the
official audio carry, the ComfyUI VAE decode and the mp4/wav mux) is the
phase-6/7/8/9 path unchanged.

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
sys.path.insert(0, os.path.join(HERE, "..", "phase6"))   # p6_layout.py (phase-6 PackedLayout, reused)
import p6_layout as L

# reuse the phase-8 helpers verbatim (same math as p8_run; p8_run is a script so
# we import the module-level helpers without executing main()).
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("p8_run_helpers", os.path.join(HERE, "..", "phase8", "p8_run.py"))
_p8 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p8)
patchify_video = _p8.patchify_video
unpatchify_video = _p8.unpatchify_video
pack_audio = _p8.pack_audio
unpack_audio = _p8.unpack_audio
simple_scheduler_sigmas = _p8.simple_scheduler_sigmas

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
VIDEO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"
VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"

HIDDEN, TEXT_DIM, HEADS, HDIM, INNER, FFN = 5376, 5120, 56, 128, 7168, 14336
VIDEO_OUT, AUDIO_OUT = 96, 32
SHIFT_V, SHIFT_A = 12.0, 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2, "ref_img": 0, "ref_audio": 2}


# ---------------------------------------------------------------------------
# ctypes binding of libp10dit.so (chunked long-sequence DiT, phase-10 ABI)
# ---------------------------------------------------------------------------
class P10Lib:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        lib = self.lib
        lib.p10_last_error.restype = ctypes.c_char_p
        lib.p10_omni_error.restype = ctypes.c_char_p
        lib.p10_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.p10_open.restype = ctypes.c_int
        lib.p10_close.argtypes = [ctypes.c_int]
        lib.p10_reset.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.p10_reset.restype = ctypes.c_int
        lib.p10_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p10_upload.restype = ctypes.c_int
        lib.p10_embed_batch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_void_p]
        lib.p10_embed_batch.restype = ctypes.c_int
        lib.p10_text_rope.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.p10_text_rope.restype = ctypes.c_int
        lib.p10_forward.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p10_forward.restype = ctypes.c_int
        lib.p10_mem_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        self.h = -1

    def err(self):
        return self.lib.p10_last_error().decode()

    def omni_err(self):
        return self.lib.p10_omni_error().decode()

    def open(self, ckpt, nlayers, with_top):
        self.h = self.lib.p10_open(ckpt.encode(), nlayers, 1 if with_top else 0)
        if self.h < 0:
            raise RuntimeError("p10_open failed: " + self.err())

    def reset(self, S, M, chunk_rows=0):
        rc = self.lib.p10_reset(self.h, S, M, chunk_rows)
        if rc != 0:
            raise RuntimeError("p10_reset failed: " + self.err())

    def upload(self, x_bf16, seg, M, tvals, cosf, sinf):
        assert x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()
        rc = self.lib.p10_upload(self.h, x_bf16.data_ptr(), seg.ctypes.data, len(seg) // 3, M,
                                 tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
        if rc != 0:
            raise RuntimeError("p10_upload failed: " + self.err())

    def embed(self, kind, rows, out_dtype=torch.bfloat16):
        """kind 0: video patch proj (f32 [n,96]); 1: audio patch proj (f32 [n,32]);
        2: condition_proj + token_refiner (bf16 [n,5120]).  Returns bf16 [n,5376]."""
        n = rows.shape[0]
        out = torch.empty((n, HIDDEN), dtype=out_dtype)
        ms = ctypes.c_double(0.0)
        kind_c = ctypes.c_int(kind)
        rc = self.lib.p10_embed_batch(self.h, kind_c, rows.contiguous().data_ptr(), n,
                                      out.data_ptr(), ctypes.byref(ms))
        if rc != 0:
            raise RuntimeError("p10_embed_batch failed: " + self.err())
        return out, ms.value

    def text_rope(self, cosf, sinf):
        rc = self.lib.p10_text_rope(self.h, cosf.shape[0], cosf.ctypes.data, sinf.ctypes.data)
        if rc != 0:
            raise RuntimeError("p10_text_rope failed: " + self.err())

    def forward(self, vid_rows, aud_rows):
        vr = np.ascontiguousarray(vid_rows, dtype=np.int32)
        ar = np.ascontiguousarray(aud_rows, dtype=np.int32)
        vo = torch.empty((len(vr), VIDEO_OUT), dtype=torch.float32)
        ao = torch.empty((len(ar), AUDIO_OUT), dtype=torch.float32)
        ms = (ctypes.c_double * 5)()
        rc = self.lib.p10_forward(self.h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar),
                                  vo.data_ptr(), ao.data_ptr(), ms)
        if rc != 0:
            raise RuntimeError("p10_forward failed: " + self.err())
        return vo, ao, ms[0], ms[1], ms[2], ms[3], ms[4]

    def mem_info(self):
        mi = (ctypes.c_longlong * 3)()
        self.lib.p10_mem_info(self.h, mi)
        return [int(x) for x in mi]



# ---------------------------------------------------------------------------
# VAE-only stage (separate process): decode + mux from final_latents.pt.
# Running the DiT (18.5 GiB of int8 weights stay resident until process exit —
# p6_close does not free the block weights) and the ComfyUI VAE decode in the
# SAME process peaks at ~29.8 GiB on the B70; splitting them keeps the DiT
# stage at ~24.3 GiB and the VAE stage at ~7 GiB (measured).
# ---------------------------------------------------------------------------
def run_vae_stage(args, t_total0):
    out_name = args.name or "xuan_xpu_p11"
    pt = args.latents_pt or os.path.join(args.out_dir, "final_latents.pt")
    lat = torch.load(pt, map_location="cpu", weights_only=False)
    x_v = lat["video_latent"]; x_a_out = lat["audio_latent"]
    timings = {"vae_stage": True}
    print(f"[orch] vae stage: latents {tuple(x_v.shape)} / {tuple(x_a_out.shape)} from {pt} "
          f"finite={bool(torch.isfinite(x_v).all())}/{bool(torch.isfinite(x_a_out).all())}", flush=True)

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
    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    if fr.ndim == 5:
        fr = fr[0]
    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())
    try:
        from PIL import Image
        for idx in sorted(set((0, fr.shape[0] // 4, fr.shape[0] // 2, 3 * fr.shape[0] // 4, fr.shape[0] - 1))):
            Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))
    except Exception as e:
        print("[orch] PIL preview skipped:", e)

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

    import av
    fps = 24
    out_mp4 = os.path.join(args.out_dir, out_name + ".mp4")
    shape = fr.shape
    t0 = time.time()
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
        a = audio_wav[0].float().clamp(-1, 1)
        if a.ndim == 1:
            a = a[:, None]
        pcm = (a.numpy() * 32767).astype(np.int16)
        layout = "stereo" if a.shape[-1] == 2 else "mono"
        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)
        af.sample_rate = sr
        af.pts = 0
        for pkt in astream.encode(af):
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    container.close()
    timings["mux_s"] = time.time() - t0
    timings["total_s"] = time.time() - t_total0
    print(f"[orch] wrote {out_mp4} ({os.path.getsize(out_mp4)/1e6:.2f} MB) in total {timings['total_s']:.1f}s", flush=True)
    if audio_wav is not None:
        import wave
        a = audio_wav[0].float().clamp(-1, 1)
        pcm = (a.numpy() * 32767).astype(np.int16)
        with wave.open(os.path.join(args.out_dir, out_name + ".wav"), "wb") as w:
            w.setnchannels(pcm.shape[-1] if pcm.ndim > 1 else 1)
            w.setsampwidth(2)
            w.setframerate(32000)
            w.writeframes(pcm.tobytes())
    json.dump(timings, open(os.path.join(args.out_dir, "timings_vae.json"), "w"), indent=1)
    print("[orch] vae timings:", json.dumps(timings), flush=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--sampler", default="euler", choices=["res_multistep", "euler"])
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--nlayers", type=int, default=50)
    ap.add_argument("--dit-lib", default="/tmp/xuan-xpu-p11/build/libp10dit.so")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--chunk", type=int, default=0,
                    help="p10 chunk rows (0 = library default; S=38710: 4096/8192 measured)")
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--name", default=None, help="output basename")
    ap.add_argument("--audio-carry", default="official", choices=["official", "legacy"])
    ap.add_argument("--stage", default="all", choices=["all", "dit", "vae"],
                    help="all = DiT + VAE decode + mux in this process (peak = DiT weights + VAE); "
                         "dit = DiT sampling only (saves final_latents.pt + timings_dit.json, exits so "
                         "the 18.5 GiB p10 weights are freed with the process); vae = load "
                         "final_latents.pt from --out-dir and decode + mux (separate process, ~7 GiB)")
    ap.add_argument("--latents-pt", default=None,
                    help="--stage vae: final_latents.pt to decode (default <out-dir>/final_latents.pt)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_total0 = time.time()
    timings = {}
    if args.ckpt is None:
        args.ckpt = CKPT
    out_name = args.name or "xuan_xpu_p11"

    if args.stage == "vae":
        return run_vae_stage(args, t_total0)

    # ---------------------------------------------------------------
    # 1. TE conditioning + text tags (p8_te.py output: [L,5120] bf16, tags)
    # ---------------------------------------------------------------
    cond_meta = json.load(open(os.path.join(args.te_dir, "cond_meta.json")))
    Ltext = int(cond_meta["L"])
    cond = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16)
    cond = cond.reshape(Ltext, TEXT_DIM)
    tf = os.path.join(args.te_dir, "text_tags.i32")
    text_tags = torch.from_numpy(np.fromfile(tf, dtype=np.int32)).to(torch.int64) if os.path.exists(tf) else torch.ones(Ltext, dtype=torch.int64)
    print(f"[orch] TE: L={Ltext} text_dim={cond.shape[1]} tags={text_tags.shape} prompt={cond_meta.get('prompt','')[:90]!r}", flush=True)

    # ---------------------------------------------------------------
    # 2. shapes: (frame_count, latent_t, audio_t)
    # ---------------------------------------------------------------
    frame_count, latent_t, audio_t = L.temporal_shape(args.frames)
    lat_h, lat_w = args.height // 16, args.width // 16
    print(f"[orch] frames={args.frames} -> frame_count(17k+5)={frame_count} latent_t={latent_t} "
          f"audio_t={audio_t} lat_h={lat_h} lat_w={lat_w}", flush=True)

    layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
    S = layout.seq_len
    print(f"[orch] PackedLayout seq_len={S} segments={layout.segments}", flush=True)
    if S % 16 != 0:
        print(f"[orch] note: S={S} % 16 != 0 (fine for p10: sidecar gets kv_len=S, K/V zero-padded to ceil64)", flush=True)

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

    seg_of = {k: (a, b) for a, b, k in layout.segments}
    ta, tb = seg_of["text"]
    aa, ab = seg_of["audio"]
    va, vb = seg_of["video"]
    n_video = vb - va
    n_audio = ab - aa
    assert n_video == latent_t * (lat_h // 2) * (lat_w // 2)
    assert n_audio == 2 * audio_t
    cond_segs = [(a, b) for a, b, k in layout.segments if k == "cond"]

    # ---------------------------------------------------------------
    # 3. initialize the XPU DiT library (chunked p10; ONE handle per process)
    # ---------------------------------------------------------------
    lib = P10Lib(args.dit_lib)
    t0 = time.time()
    lib.open(args.ckpt, args.nlayers, True)
    timings["dit_load_s"] = time.time() - t0
    print(f"[orch] p10 DiT loaded ({args.nlayers} layers + top): {timings['dit_load_s']:.2f}s  omni={lib.omni_err()!r}", flush=True)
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
    # 5. initial latents (noise) — ComfyUI SamplerCustomAdvanced flow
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
        vrows = patchify_video(vid_lat).contiguous().numpy()
        arows = pack_audio(aud_lat).contiguous().numpy()
        ve, msv = lib.embed(0, torch.from_numpy(vrows), torch.bfloat16)
        ae, msa = lib.embed(1, torch.from_numpy(arows), torch.bfloat16)
        x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
        x[ta:tb] = text_emb
        x[aa:ab] = ae
        x[va:vb] = ve
        return x, msv + msa

    def mod_segments_for(sigma_v):
        ts = max(float(sigma_v), 1e-6)
        t_v = 1.0 - ts
        t_a = 1.0 - L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, VISUAL_COND_TIMESTEP), "cond_audio": max(t_a, AUDIO_COND_TIMESTEP),
                 "ref_img": max(t_v, VISUAL_COND_TIMESTEP), "ref_audio": max(t_a, AUDIO_COND_TIMESTEP)}
        used = {t_v, t_a} | {seg_t[kind] for _, _, kind in layout.segments}
        unique_t = sorted(set(round(v, 6) for v in used))
        if len(unique_t) < M_FIXED:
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
    t0 = time.time()
    lib.reset(S, M_FIXED, args.chunk)
    timings["p10_reset_s"] = time.time() - t0
    mi = lib.mem_info()
    timings["p10_mem_mib"] = [round(x / 2**20, 1) for x in mi]
    print(f"[orch] p10 reset S={S} M={M_FIXED} chunk={args.chunk}: {timings['p10_reset_s']:.2f}s "
          f"mem weights/ws/total MiB {timings['p10_mem_mib']}", flush=True)
    print(f"[orch] sampler={args.sampler} steps={args.steps} shift_v={SHIFT_V} shift_a={SHIFT_A} "
          f"audio_scale={audio_scale} sigmas={[round(float(s), 5) for s in sigmas]}", flush=True)

    timings["forward_ms"] = []
    timings["final_ms"] = []
    timings["embed_ms"] = []
    timings["attn_ms"] = []
    timings["kv_ms"] = []
    timings["mlp_ms"] = []
    timings["upload_ms"] = []

    def model_step(x_v_c, x_a_c, sigma_v):
        ts = max(float(sigma_v), 1e-6)
        sigma_a = L.time_shift_sigma(ts, SHIFT_V, SHIFT_A)
        carry = sigma_a / ts
        x_v_in = x_v_c
        x_a_model_in = x_a_c * carry
        xpack, ms_e = embed_packed(x_v_in, x_a_model_in)
        timings["embed_ms"].append(ms_e)
        unique_t, segs = mod_segments_for(ts)
        seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
        tvals = torch.tensor(unique_t, dtype=torch.float32).numpy().astype(np.float32)
        t0u = time.time()
        lib.upload(xpack, seg_np, len(unique_t), tvals, cosf, sinf)
        timings["upload_ms"].append((time.time() - t0u) * 1000.0)
        vrows, arows, mblk, mfin, mattn, mkv, mmlp = lib.forward(list(range(va, vb)), list(range(aa, ab)))
        timings["forward_ms"].append(mblk)
        timings["final_ms"].append(mfin)
        timings["attn_ms"].append(mattn)
        timings["kv_ms"].append(mkv)
        timings["mlp_ms"].append(mmlp)
        raw_v = -unpatchify_video(vrows, latent_t, lat_h // 2, lat_w // 2, 24)
        raw_a = -unpack_audio(arows)
        carry_term = (1.0 - audio_scale) * (x_a_c * carry)
        coef = 1.0 + (audio_scale - 1.0) * sigma_a
        out_a = carry_term + coef * raw_a
        return raw_v, out_a

    t0 = time.time()
    if args.sampler == "euler":
        for i in range(len(sigmas) - 1):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            mv, ma = model_step(x_v, x_a, sigma)
            x_v = x_v + mv * (sigma_next - sigma)
            x_a = x_a + ma * (sigma_next - sigma)
            print(f"[orch] euler step {i}: sigma {sigma:.5f} -> {sigma_next:.5f} done; "
                  f"x_v rms {x_v.pow(2).mean().sqrt():.4f} x_a rms {x_a.pow(2).mean().sqrt():.4f} "
                  f"finite={bool(torch.isfinite(x_v).all())}/{bool(torch.isfinite(x_a).all())}", flush=True)
    else:
        old_denoised_v = None
        old_denoised_a = None
        old_sigma_down = None
        t_fn = lambda s: -math.log(max(s, 1e-30))
        phi1 = lambda t: math.expm1(t) / t if abs(t) > 1e-12 else 1.0
        phi2 = lambda t: (phi1(t) - 1.0) / t if abs(t) > 1e-12 else 0.5
        for i in range(len(sigmas) - 1):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            mv, ma = model_step(x_v, x_a, sigma)
            den_v = x_v - sigma * mv
            den_a = x_a - sigma * ma
            if old_denoised_v is None or sigma_next == 0.0:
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
                  f"x_v rms {x_v.pow(2).mean().sqrt():.4f} x_a rms {x_a.pow(2).mean().sqrt():.4f} "
                  f"finite={bool(torch.isfinite(x_v).all())}/{bool(torch.isfinite(x_a).all())}", flush=True)
    timings["sampler_s"] = time.time() - t0

    x_a_out = x_a / audio_scale
    print(f"[orch] sampling done in {timings['sampler_s']:.1f}s; final latents video {tuple(x_v.shape)} "
          f"audio {tuple(x_a_out.shape)} finite={bool(torch.isfinite(x_v).all())}/{bool(torch.isfinite(x_a_out).all())}", flush=True)

    torch.save({"video_latent": x_v.cpu(), "audio_latent": x_a_out.cpu()},
               os.path.join(args.out_dir, "final_latents.pt"))
    timings["total_before_vae_s"] = time.time() - t_total0
    print(f"[orch] DiT part: {timings['total_before_vae_s']:.1f}s  (load {timings['dit_load_s']:.1f}s, "
          f"text_refiner {timings['text_refiner_s']:.2f}s, sampler {timings['sampler_s']:.1f}s; "
          f"forward ms {[round(x,1) for x in timings['forward_ms']]} final ms {[round(x,1) for x in timings['final_ms']]})", flush=True)
    print(f"[orch] p10 forward breakdown (ms/step): attn {[round(x,1) for x in timings['attn_ms']]} "
          f"kv {[round(x,1) for x in timings['kv_ms']]} mlp {[round(x,1) for x in timings['mlp_ms']]} "
          f"upload {[round(x,1) for x in timings['upload_ms']]}", flush=True)

    if args.skip_vae or args.stage == "dit":
        json.dump(timings, open(os.path.join(args.out_dir, "timings_dit.json"), "w"), indent=1)
        print("[orch] --stage dit/--skip-vae: stopping after latents (timings_dit.json saved)", flush=True)
        return

    # ---------------------------------------------------------------
    # 8. VAE decode (ComfyUI owner venv, torch-xpu)
    # ---------------------------------------------------------------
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
    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    if fr.ndim == 5:
        fr = fr[0]
    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())
    try:
        from PIL import Image
        for idx in (0, fr.shape[0] // 4, fr.shape[0] // 2, 3 * fr.shape[0] // 4, fr.shape[0] - 1):
            Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))
    except Exception as e:
        print("[orch] PIL preview skipped:", e)

    # ---------------------------------------------------------------
    # 9. audio VAE decode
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
    t0 = time.time()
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
        a = audio_wav[0].float().clamp(-1, 1)
        if a.ndim == 1:
            a = a[:, None]
        pcm = (a.numpy() * 32767).astype(np.int16)
        layout = "stereo" if a.shape[-1] == 2 else "mono"
        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)
        af.sample_rate = sr
        af.pts = 0
        for pkt in astream.encode(af):
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    container.close()
    timings["mux_s"] = time.time() - t0
    timings["total_s"] = time.time() - t_total0
    print(f"[orch] wrote {out_mp4} ({os.path.getsize(out_mp4)/1e6:.2f} MB) in total {timings['total_s']:.1f}s", flush=True)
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
