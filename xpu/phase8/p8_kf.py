#!/usr/bin/env python3
"""Phase-8 FL2VA keyframe prep: image -> resized canvas image + video-VAE latent.

Original code (Apache-2.0, xuan-xpu-port).  Uses the owner venv's ComfyUI as a
read-only library:
  * `comfy.utils.common_upscale` (lanczos) for the same resize the
    MiniMaxH3ImageToVideo node applies: first_frame = plain stretch
    (crop "disabled"), last_frame = aspect-preserving cover-crop ("center").
  * `comfy.sd.VAE` on the xpu with the fp16 video VAE checkpoint
    (`minimax_h3_video_vae_fp16.safetensors`) for the keyframe encode; the
    output is the normalised latent [1,24,1,H/16,W/16] float32 (the same
    `vae.encode(image)` call the node makes).

Usage:
  p8_kf.py --image FILE --width 512 --height 768 --crop center \
           --out-npy resized.npy --out-pt latent.pt
  p8_kf.py --image FILE --width 512 --height 768 --crop disabled --out-npy ... --out-pt ...

The resized image is saved as uint8 [H,W,3] RGB (float32/255 == node image),
and as float32 [1,H,W,3] in [0,1] in `*.f32.pt` (what the TE tokenizer wants).
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
VIDEO_VAE_FP16 = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"


def load_image_01(path):
    """PNG -> torch float32 [1,H,W,3] in [0,1] (ComfyUI LoadImage semantics)."""
    from PIL import Image
    import numpy as np
    import torch
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a).unsqueeze(0)  # [1,H,W,3]


def resize_like_node(image, width, height, crop):
    """image [1,H,W,3] -> [1,height,width,3] (lanczos; crop disabled|center).
    Same call the MiniMaxH3ImageToVideo/AddGuide nodes make."""
    import comfy.utils
    samples = image[..., :3].movedim(-1, 1)            # [1,3,H,W]
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1).contiguous()


def encode_video_vae(vae, image):
    """image [1,H,W,3] float32 in [0,1] -> latent [1,24,1,H/16,W/16] f32 (node: vae.encode)."""
    import torch
    with torch.no_grad():
        z = vae.encode(image)
    return z.float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--crop", default="center", choices=["disabled", "center"])
    ap.add_argument("--out-npy", required=True, help="resized uint8 RGB [H,W,3]")
    ap.add_argument("--out-pt", required=True, help="latent .pt (also resized f32 stored inside)")
    ap.add_argument("--vae", default=VIDEO_VAE_FP16)
    args = ap.parse_args()

    sys.path.insert(0, VENDOR)
    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    import comfy.model_management as mm

    t0 = time.time()
    img = load_image_01(args.image)
    r = resize_like_node(img, args.width, args.height, args.crop)
    print(f"[kf] {os.path.basename(args.image)} {tuple(img.shape)} -> {tuple(r.shape)} crop={args.crop} ({time.time()-t0:.2f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npy)), exist_ok=True)

    t0 = time.time()
    sd, md = comfy.utils.load_torch_file(args.vae, safe_load=True, return_metadata=True)
    vvae = comfy.sd.VAE(sd=sd, metadata=md, device=mm.vae_device(), dtype=torch.bfloat16)
    t_load = time.time() - t0
    t0 = time.time()
    z = encode_video_vae(vvae, r)
    t_enc = time.time() - t0
    print(f"[kf] vae load {t_load:.2f}s encode {t_enc:.2f}s -> latent {tuple(z.shape)} rms {z.pow(2).mean().sqrt():.4f} finite={bool(torch.isfinite(z).all())}", flush=True)

    u8 = (r[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    np.save(args.out_npy, u8)
    torch.save({"latent": z, "resized": r, "image": args.image,
                "crop": args.crop, "vae": args.vae}, args.out_pt)
    print(f"[kf] wrote {args.out_npy} {u8.shape} and {args.out_pt}", flush=True)


if __name__ == "__main__":
    main()
