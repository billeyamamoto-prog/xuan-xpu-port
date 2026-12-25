#!/usr/bin/env python3
"""Phase-8 FL2VA gold: run the official ComfyUI path for the same first/last-frame
conditioning we feed to the XPU DiT.

What it does (owner venv, ComfyUI vendor read-only):
  * rebuilds the conditioning exactly like the MiniMaxH3ImageToVideo node:
      - images = the p8_kf.py resized images (plain stretch first frame, center
        crop last frame), tokenized as "<Picture k>: " + vision blocks + prompt
        (done in p8_te.py → cond [L,5120] + minimax_token_tags)
      - keyframes = {"resolved_frame_index": 0|frame_count-1, "latent":
        vae.encode(image)} (the same VAE latents p8_kf.py encoded)
  * loads the fl2va int8 convrot checkpoint through comfy.sd.load_diffusion_model
    (the blueprint's UNETLoader) and runs the official SamplerCustomAdvanced
    path: BasicGuider(cond) → guider.sample(RandomNoise(seed).generate_noise(...),
        empty AV latent, KSamplerSelect(sampler), BasicScheduler(simple, steps))
  * saves the gold x trajectory (per-step callback rms), the final latents
    (video [1,24,T,H,W], audio [1,32,2,T]), the decoded frames (video int8 VAE +
    audio VAE, ComfyUI decode) and the input noise.

The gold is used only as the reference for parity (same prompt / keyframes /
seed / sigmas as p8_run.py).

Usage:
  p8_gold_fl2va.py --seed 1 --frames 39 --width 512 --height 768 \
      --steps 4 --sampler euler \
      --te-dir te_fl2va --first-frame-pt kf_first.pt --last-frame-pt kf_last.pt \
      --out-dir gold_out
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
CKPT_FL2VA = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
              "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
VIDEO_VAE_INT8 = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"
TEXT_DIM = 5120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--te-dir", required=True, help="p8_te.py output dir (cond.bf16, text_tags.i32, cond_meta.json)")
    ap.add_argument("--first-frame-pt", default=None)
    ap.add_argument("--last-frame-pt", default=None)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt", default=CKPT_FL2VA)
    ap.add_argument("--no-decode", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, VENDOR)
    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    import comfy.samplers
    import comfy.nested_tensor
    import comfy.model_management as mm
    from comfy_extras.nodes_minimax_h3 import temporal_shape
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, Guider_Basic

    torch.set_grad_enabled(False)

    # ---- 1. conditioning: same tensors the node would produce ----
    cond_meta = json.load(open(os.path.join(args.te_dir, "cond_meta.json")))
    Ltext = int(cond_meta["L"])
    cond = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, TEXT_DIM)
    tags = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    print(f"[gold] TE cond {tuple(cond.shape)} tags tag0={int((tags == 0).sum())} tag1={int((tags == 1).sum())}", flush=True)

    frame_count, latent_t, audio_t = temporal_shape(args.frames)
    lat_h, lat_w = args.height // 16, args.width // 16
    print(f"[gold] temporal: frames={frame_count} latent_t={latent_t} audio_t={audio_t} lat {lat_h}x{lat_w}", flush=True)

    keyframes = []
    if args.first_frame_pt:
        z = torch.load(args.first_frame_pt, map_location="cpu", weights_only=False)["latent"].float()
        keyframes.append({"resolved_frame_index": 0, "latent": z})
    if args.last_frame_pt:
        z = torch.load(args.last_frame_pt, map_location="cpu", weights_only=False)["latent"].float()
        keyframes.append({"resolved_frame_index": frame_count - 1, "latent": z})
    print(f"[gold] keyframes {[(k['resolved_frame_index'], tuple(k['latent'].shape)) for k in keyframes]}", flush=True)

    latent = {"samples": comfy.nested_tensor.NestedTensor((
        torch.zeros([1, 24, latent_t, lat_h, lat_w]),
        torch.zeros([1, 32, 2, audio_t])))}
    # the conditioning the node hands to BasicGuider: [[cross_attn [B,L,5120], pooled_dict]]
    positive = [[cond.unsqueeze(0).float(), {"minimax_token_tags": tags, "minimax_keyframes": keyframes}]]

    # ---- 2. model (blueprint: UNETLoader fl2va int8 convrot, weight_dtype default) ----
    t0 = time.time()
    model_patcher = comfy.sd.load_diffusion_model(args.ckpt, model_options={"dtype": torch.bfloat16})
    print(f"[gold] model loaded {time.time()-t0:.1f}s", flush=True)

    guider = Guider_Basic(model_patcher)   # the BasicGuider node; cfg=1.0 (CFGGuider default)
    guider.set_conds(positive)
    sampler = comfy.samplers.sampler_object(args.sampler)
    sigmas = comfy.samplers.calculate_sigmas(model_patcher.get_model_object("model_sampling"), args.scheduler, args.steps).cpu()
    print(f"[gold] sampler={args.sampler} scheduler={args.scheduler} sigmas={[round(float(s),5) for s in sigmas]}", flush=True)

    noise = Noise_RandomNoise(args.seed)
    n_samples = noise.generate_noise(latent)
    np.save(os.path.join(args.out_dir, "gold_noise_v.npy"), n_samples.tensors[0].float().numpy())
    np.save(os.path.join(args.out_dir, "gold_noise_a.npy"), n_samples.tensors[1].float().numpy())

    traj = []

    def callback(step, denoised, x, total_steps):
        xv, xa = x.unbind()
        traj.append({"step": step, "x_v_rms": float(xv.float().pow(2).mean().sqrt()),
                     "x_a_rms": float(xa.float().pow(2).mean().sqrt())})

    # first-step model output: wrap the guider's predict_noise (called by sampling_function)
    first_out = {}
    orig_predict = guider.predict_noise

    def predict_noise(x, timestep, model_options={}, seed=None):
        out = orig_predict(x, timestep, model_options=model_options, seed=seed)
        if not first_out:
            first_out["x"] = x.float().cpu().clone()
            first_out["out"] = out.float().cpu().clone()
            first_out["timestep"] = timestep.float().cpu().clone()
        return out
    guider.predict_noise = predict_noise

    t0 = time.time()
    samples = guider.sample(n_samples, latent["samples"], sampler, sigmas, seed=args.seed, callback=callback)
    print(f"[gold] sampled in {time.time()-t0:.1f}s", flush=True)
    xv, xa = samples.unbind()
    print("[gold] final latent rms", float(xv.float().pow(2).mean().sqrt()), float(xa.float().pow(2).mean().sqrt()), flush=True)
    torch.save({"video_latent": xv.cpu(), "audio_latent": xa.cpu()}, os.path.join(args.out_dir, "final_latents.pt"))
    torch.save(first_out, os.path.join(args.out_dir, "first_step.pt"))
    json.dump({"traj": traj, "sigmas": [float(s) for s in sigmas]}, open(os.path.join(args.out_dir, "traj.json"), "w"))

    # ---- 3. decode (same VAE as our p8_run: int8 video VAE, fp32 audio VAE) ----
    if args.no_decode:
        return
    t0 = time.time()
    vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE_INT8, safe_load=True, return_metadata=True)
    vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)
    with torch.no_grad():
        frames = vvae.decode(xv.to(device=mm.vae_device(), dtype=torch.float32))
    print(f"[gold] video decode {time.time()-t0:.1f}s shape {tuple(frames.shape)}", flush=True)
    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    if fr.ndim == 5:
        fr = fr[0]
    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())
    from PIL import Image
    for idx in (0, fr.shape[0] // 2, fr.shape[0] - 1):
        Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))
    t0 = time.time()
    asd, amd = comfy.utils.load_torch_file(AUDIO_VAE, safe_load=True, return_metadata=True)
    avae = comfy.sd.VAE(sd=asd, metadata=amd, device=mm.vae_device(), dtype=torch.float32)
    with torch.no_grad():
        audio_out = avae.decode(xa.to(device=mm.vae_device(), dtype=torch.float32))
    print(f"[gold] audio decode {time.time()-t0:.1f}s shape {tuple(audio_out.shape)}", flush=True)
    np.save(os.path.join(args.out_dir, "audio_out.npy"), audio_out.detach().cpu().float().numpy())


if __name__ == "__main__":
    main()
