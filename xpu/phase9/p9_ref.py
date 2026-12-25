#!/usr/bin/env python3
"""Phase-9 Ref2VA reference prep: reference images / videos / audio -> the
per-item "ref_items" presentation + the "ref_blocks" payload the DiT layout
consumes, following the MiniMaxH3ReferenceToVideo node semantics
(comfy_extras/nodes_minimax_h3.py, read-only semantics; original code).

Original code (Apache-2.0, xuan-xpu-port).  Owner venv/ComfyUI read-only use:
  * `comfy.utils.common_upscale(lanczos, crop="disabled")` for the resize;
  * `comfy.sd.VAE` (fp16 video VAE checkpoint => encode; int8/fp32 only for decode)
    `vae.encode(image)` / `vae.encode(frames)` for the reference video VAE latents
    ([1,24,1|vt,H/16,W/16], normalised);
  * `comfy.sd.VAE` on the fp32 audio VAE checkpoint `vae.encode(waveform)`
    ([1,2,L] 32 kHz in [-1,1] -> [1,32,2,T], normalised; L right-padded to 800);
  * `comfy.audio.resample` for non-32k audio (same as the node).

Semantics implemented (same as MiniMaxH3ReferenceToVideo):
  image  : ref_image_size "match": scale = min(1, sqrt((W*H)/(w*h))) (down only);
           "max": scale = min(1, 2048 / min(w,h)).  Tw/Th = max(32, round(x*scale/32)*32);
           resized = common_upscale(img[:1], Tw, Th, lanczos, "disabled");
           ref_item = {"type": "image", "data": resized};  (no VAE => no block)
           block    = {"kind": "image", "latent_h": Th//16, "latent_w": Tw//16, "latent": z}
  video  : cw,ch = adapt_canvas(vw,vh) (768 short edge, 768*1344 area cap, round to 32);
           if vw*vh < cw*ch: cw,ch = round32(vw), round32(vh)  (never upscale)
           frames = common_upscale(frames, cw, ch, lanczos, "disabled")[:frame_count];
           n = len(frames) snapped down to 17k+5 (n%17==5, n>=5);
           Qwen sees frames[::2] (2 fps) with timestamps i/2 (the tokenizer does the
           <Video k>: "<T.T seconds>" <2-frame vision block> presentation);
           z = vae.encode(frames[:n])  (clip_length=17 chunking + token_drop=3)
           block = {"kind": "video_audio" if soundtrack else "video", "latent_t": z.shape[2],
                    "latent_h": ch//16, "latent_w": cw//16, "ref_audio_t": rt,
                    "latent": z, "audio_latent": audio_z}
  audio  : ref_item = {"type": "audio"} (never enters Qwen: just <Audio j>: label);
           z = audio_vae.encode(resample(waveform[...,:1], sr, 32000))  -> [1,32,2,T]
           block = {"kind": "audio", "ref_audio_t": T, "audio_latent": z}

Presentation order (fixed): images (Picture i), then per video: [audio (its
soundtrack) then video (Video k)], then standalone audios.  Ordinals 1-based per
type.  The prompt refers to them as <Picture i> / <Video k> / <Audio j>.

Writes to --out-dir:
  ref_items.json  (the tokenizer items: for image/video the "data" is saved as
                   <name>_resized.npy uint8 RGB [..,H,W,3] / [T,H,W,3]; for video
                   the 2 fps sampled frames <name>_qwen.npy + timestamps)
  ref_blocks.pt   (torch.save of the block list; tensors on cpu float32)
  ref_meta.json   (sizes, names, timings)

Usage:
  p9_ref.py --out-dir refs --width 512 --height 768 --frames 39 \
      --image FILE --video FILE [--video-audio FILE] --audio FILE ...
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import math
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
VIDEO_VAE_FP16 = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE_FP32 = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"

CANVAS_MULTIPLE = 32
FPS = 24
REF_IMAGE_SHORT_EDGE = 2048
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344


def _round32(x):
    return max(CANVAS_MULTIPLE, int(round(x / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)


def adapt_canvas(width, height):
    """768-short-edge canvas with 768*1344 area cap, per-axis round to 32."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return _round32(nom_w), _round32(nom_h)


def ref_image_size(w, h, target_w, target_h, mode):
    """Reference image sizing: 'match' (generation pixel area) or 'max' (2048 short edge)."""
    if mode == "match":
        scale = min(1.0, math.sqrt((target_w * target_h) / (w * h)))
    else:
        scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
    return _round32(w * scale), _round32(h * scale)


class RefPrep:
    """Owner-venv VAE encode helpers (lazy loaded)."""

    def __init__(self, video_vae=VIDEO_VAE_FP16, audio_vae=AUDIO_VAE_FP32):
        sys.path.insert(0, VENDOR)
        import torch
        import comfy.sd
        import comfy.utils
        import comfy.model_management as mm
        self.torch = torch
        self.mm = mm
        self.comfy_sd = comfy.sd
        self.comfy_utils = comfy.utils
        self.video_vae_path = video_vae
        self.audio_vae_path = audio_vae
        self._vvae = None
        self._avae = None
        self.t_load = 0.0
        self.t_encode = 0.0

    def _load(self):
        torch = self.torch
        if self._vvae is None:
            t0 = time.time()
            sd, md = self.comfy_utils.load_torch_file(self.video_vae_path, safe_load=True, return_metadata=True)
            self._vvae = self.comfy_sd.VAE(sd=sd, metadata=md, device=self.mm.vae_device(), dtype=torch.bfloat16)
            self.t_load += time.time() - t0
        if self._avae is None:
            t0 = time.time()
            sd, md = self.comfy_utils.load_torch_file(self.audio_vae_path, safe_load=True, return_metadata=True)
            self._avae = self.comfy_sd.VAE(sd=sd, metadata=md, device=self.mm.vae_device(), dtype=torch.float32)
            self.t_load += time.time() - t0

    def encode_video(self, frames):
        """frames: [T,H,W,3] float32 in [0,1] (ComfyUI image batch) -> latent [1,24,vt,H/16,W/16]."""
        torch = self.torch
        self._load()
        t0 = time.time()
        with torch.no_grad():
            z = self._vvae.encode(frames)
        self.t_encode += time.time() - t0
        return z.float().cpu()

    def encode_audio(self, waveform, sr):
        """waveform: torch [B, C, L] f32 (C=2) at sr -> latent [1,32,2,T] normalised."""
        torch = self.torch
        import comfy.audio
        self._load()
        if sr != 32000:
            waveform = comfy.audio.resample(waveform.float(), sr, 32000)
        # the audio VAE encode takes [B, L, C] (the node does waveform[:1].movedim(1, -1))
        if waveform.ndim == 3 and waveform.shape[1] == 2:
            waveform = waveform[:1].movedim(1, -1)
        t0 = time.time()
        with torch.no_grad():
            z = self._avae.encode(waveform[:1])
        self.t_encode += time.time() - t0
        return z.float().cpu()


# ---------------------------------------------------------------------------
# input loaders (files are our own p7/p8 samples; no owner private media)
# ---------------------------------------------------------------------------
def load_image(path):
    """PNG/JPG -> torch float32 [1,H,W,3] in [0,1] (ComfyUI LoadImage)."""
    from PIL import Image
    import numpy as np
    import torch
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a).unsqueeze(0)


def load_video_frames(path):
    """mp4 -> torch float32 [T,H,W,3] in [0,1] (all frames, 24 fps assumed)."""
    import av
    import numpy as np
    import torch
    out = []
    with av.open(path) as c:
        for fr in c.decode(video=0):
            a = fr.to_ndarray(format="rgb24")
            out.append(a)
    arr = np.stack(out, 0).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def load_audio_wav(path):
    """wav -> (torch float32 [1,2,L], sample_rate)."""
    import wave
    import numpy as np
    import torch
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    if nch > 1:
        a = a.reshape(-1, nch).T
    else:
        a = a[None]
    return torch.from_numpy(a.copy()).unsqueeze(0), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=39, help="target frame count (17k+5 snapped)")
    ap.add_argument("--ref-image-size", default="match", choices=["match", "max"])
    ap.add_argument("--image", action="append", default=[], help="reference image path (repeatable)")
    ap.add_argument("--video", action="append", default=[], help="reference video path (repeatable)")
    ap.add_argument("--video-audio", action="append", default=[], help="soundtrack wav paired by index with --video")
    ap.add_argument("--audio", action="append", default=[], help="standalone reference audio wav (repeatable)")
    ap.add_argument("--video-vae", default=VIDEO_VAE_FP16)
    ap.add_argument("--audio-vae", default=AUDIO_VAE_FP32)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, VENDOR)
    import numpy as np
    import torch
    import comfy.utils

    t_all = time.time()
    prep = RefPrep(args.video_vae, args.audio_vae)
    timings = {}

    target_frame_count = args.frames
    while target_frame_count % 17 != 5:
        target_frame_count += 1

    items = []       # [{type, data_file, timestamps?}] / [{type:"audio"}]
    blocks = []      # DiT payload blocks
    meta = {"images": [], "videos": [], "audios": []}

    def resize(frames, w, h):
        """frames [N,H,W,3] -> [N,h,w,3] (lanczos, stretch: crop disabled)."""
        samples = frames[..., :3].movedim(-1, 1)            # [N,3,H,W]
        samples = comfy.utils.common_upscale(samples, w, h, "lanczos", "disabled")
        return samples.movedim(1, -1).contiguous()

    # ---- images ----
    for i, p in enumerate(args.image):
        t0 = time.time()
        img = load_image(p)
        h, w = img.shape[1], img.shape[2]
        tw, th = ref_image_size(w, h, args.width, args.height, args.ref_image_size)
        resized = resize(img[:1], tw, th)
        name = f"image_{i}"
        np.save(os.path.join(args.out_dir, name + "_resized.npy"),
                (resized[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy())
        items.append({"type": "image", "data_file": name + "_resized.npy"})
        z = prep.encode_video(resized)
        blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})
        meta["images"].append({"path": p, "orig_wh": [w, h], "resized_wh": [tw, th], "latent": list(z.shape),
                               "rms": float(z.pow(2).mean().sqrt()), "s": time.time() - t0})
        print(f"[ref] image {i}: {w}x{h} -> {tw}x{th} latent {tuple(z.shape)} rms {meta['images'][-1]['rms']:.4f} "
              f"({time.time()-t0:.2f}s)", flush=True)

    # ---- videos (with optional index-paired soundtrack) ----
    for i, p in enumerate(args.video):
        t0 = time.time()
        frames = load_video_frames(p)
        vh, vw = frames.shape[1], frames.shape[2]
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw, ch = _round32(vw), _round32(vh)
        frames = resize(frames, cw, ch)
        if frames.shape[0] > target_frame_count:
            frames = frames[:target_frame_count]
        n = frames.shape[0]
        if n < 5:
            raise ValueError("reference videos need at least 5 frames")
        while n % 17 != 5:
            n -= 1
        frames = frames[:n]
        name = f"video_{i}"
        soundtrack = args.video_audio[i] if i < len(args.video_audio) else None
        audio_z, rt = None, 0
        if soundtrack:
            items.append({"type": "audio"})
            wave, sr = load_audio_wav(soundtrack)
            audio_z = prep.encode_audio(wave, sr)
            rt = int(audio_z.shape[-1])
            meta["audios"].append({"path": soundtrack, "kind": "video_audio", "sr": sr,
                                   "samples": int(wave.shape[-1]), "ref_audio_t": rt,
                                   "latent": list(audio_z.shape)})
        sample_idx = list(range(0, n, FPS // 2))
        qwen_frames = frames[sample_idx]
        np.save(os.path.join(args.out_dir, name + "_qwen.npy"),
                (qwen_frames.clamp(0, 1) * 255).round().to(torch.uint8).numpy())
        items.append({"type": "video", "data_file": name + "_qwen.npy", "timestamps": [k / 2.0 for k in range(len(sample_idx))]})
        z = prep.encode_video(frames)
        assert z.shape[2] == ((n - 5) // 17) * 5 + 2, (z.shape, n)
        blocks.append({"kind": "video_audio" if rt else "video", "latent_t": int(z.shape[2]),
                       "latent_h": ch // 16, "latent_w": cw // 16, "ref_audio_t": rt,
                       "latent": z, "audio_latent": audio_z})
        meta["videos"].append({"path": p, "orig_wh": [vw, vh], "canvas_wh": [cw, ch], "frames_in": int(frames.shape[0]),
                               "frame_count": n, "latent": list(z.shape), "ref_audio_t": rt,
                               "qwen_frames": len(sample_idx), "s": time.time() - t0})
        print(f"[ref] video {i}: {vw}x{vh} -> {cw}x{ch} n={n} latent {tuple(z.shape)} qwen_frames={len(sample_idx)} "
              f"soundtrack={soundtrack} rt={rt} ({time.time()-t0:.2f}s)", flush=True)

    # ---- standalone audios ----
    for i, p in enumerate(args.audio):
        t0 = time.time()
        items.append({"type": "audio"})
        wave, sr = load_audio_wav(p)
        audio_z = prep.encode_audio(wave, sr)
        rt = int(audio_z.shape[-1])
        blocks.append({"kind": "audio", "ref_audio_t": rt, "audio_latent": audio_z})
        meta["audios"].append({"path": p, "kind": "audio", "sr": sr, "samples": int(wave.shape[-1]),
                               "ref_audio_t": rt, "latent": list(audio_z.shape), "rms": float(audio_z.pow(2).mean().sqrt()),
                               "s": time.time() - t0})
        print(f"[ref] audio {i}: sr={sr} samples={int(wave.shape[-1])} -> rt={rt} latent {tuple(audio_z.shape)} "
              f"({time.time()-t0:.2f}s)", flush=True)

    timings["vae_load_s"] = prep.t_load
    timings["encode_s"] = prep.t_encode
    timings["total_s"] = time.time() - t_all
    meta["timings"] = timings
    meta["ref_image_size"] = args.ref_image_size
    meta["items"] = items
    meta["n_items"] = len(items)
    meta["n_blocks"] = len(blocks)
    json.dump(meta, open(os.path.join(args.out_dir, "ref_meta.json"), "w"), indent=1)
    json.dump(items, open(os.path.join(args.out_dir, "ref_items.json"), "w"), indent=1)
    torch.save(blocks, os.path.join(args.out_dir, "ref_blocks.pt"))
    print(f"[ref] wrote {args.out_dir}: {len(items)} items, {len(blocks)} blocks; timings {timings}", flush=True)


if __name__ == "__main__":
    main()
