#!/usr/bin/env python3
"""Phase 49 (item 141): minimal owner gold for T2VA parity via the ComfyUI
MiniMax-H3 vendor path (READ-ONLY import + forward hooks; no vendor edits).

Gold definition (same minimal sample as the phase-48/49 XPU CLI T2VA run):
  * prompt "a cat sitting on a wooden chair" -> phase-26 owner TE gold
    hidden_f32 [7,5120] (owner MiniMaxH3 TE run; token ids
    [64,8251,11699,389,264,22360,10496] - our tokenizer reproduces them
    bit-exact);
  * shape: width=height=64 -> lat_h=lat_w=4; frames 8 -> temporal_shape snaps
    to 22 frames -> latent_t=5; audio_t = round(22/24*40)=37? (owner formula);
    video latent [1,24,5,4,4], audio latent [1,32,2,audio_t];
  * sampling: steps=1, sigma_v=1.0, sigma_a=time_shift_sigma(1.0,12,3)=1.0;
    euler: x_next = x + (0-1)*v = x - v (x0 = x - v);
  * initial latent: the CLI's phase-48 deterministic seeded pattern
    (splitmix64(seed=42) in [-0.25,0.25); same stream for video then audio);
  * model eval through the owner ComfyUI sampling path:
    comfy.sd.load_diffusion_model(ref2va int8 convrot ckpt) +
    Guider_Basic + sampler_object("euler") + sigmas [1,0] (custom noise
    object returns the deterministic latent, latent_image zeros ->
    x = noise*sigma = noise at sigma=1);
  * decode: video VAE fp16 (xpu-av-vd checkpoint) + audio VAE fp32 (owner
    comfy.sd.VAE decode), save frames/audio + latents + v_pred.

Run on B70 with the owner venv (read-only):
  /home/imbelliz/h3-intel/.venv-xpu/bin/python p49_t2va_gold.py --out-dir DIR
"""
import argparse, io, json, os, sys, time, zipfile
import numpy as np

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
CKPT_DIT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
VIDEO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"
TE_GOLD = "/tmp/xuan-xpu-p49_out/gold.npz"
TEXT_DIM = 5120


def splitmix64_initial(total, seed=42):
    """Phase-48 CLI seed_initial_latent pattern (xpu_pipeline.cpp):
    st=seed; st += 0x9e3779b97f4a7c15; z=mix(st); u=(z>>40)/2^24;
    x = 0.5*u - 0.25."""
    out = np.empty(total, dtype=np.float32)
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    for i in range(total):
        st = (st + 0x9e3779b97f4a7c15) & 0xFFFFFFFFFFFFFFFF
        z = st
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = np.float32(z >> 40) / np.float32(16777216.0)
        out[i] = np.float32(0.5) * u - np.float32(0.25)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--frames", type=int, default=8)
    # Phase 49: the XPU CLI sample shape is latent_t=5, lat 4x4, audio_t=5
    # (from --frames 8 -> snap 22 -> latent_t=length/4=5; audio T = latent_t).
    # That differs from the owner temporal_shape(22) = (22,7,37); the gold uses
    # the CLI's actual DiT input shapes (latent_t=5, audio_t=5) - the
    # latent_t/audio_t convention gap is listed for phase 50.
    ap.add_argument("--latent-t", type=int, default=5)
    ap.add_argument("--audio-t", type=int, default=5)
    ap.add_argument("--te-gold", default=TE_GOLD)
    ap.add_argument("--no-decode", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, VENDOR)
    import torch
    torch.set_grad_enabled(False)
    import comfy.sd, comfy.utils, comfy.samplers, comfy.nested_tensor
    import comfy.model_management as mm
    from comfy_extras.nodes_minimax_h3 import temporal_shape
    from comfy_extras.nodes_custom_sampler import Guider_Basic

    frame_count, latent_t_owner, audio_t_owner = temporal_shape(args.frames)
    latent_t, audio_t = args.latent_t, args.audio_t
    lat_h, lat_w = args.height // 16, args.width // 16
    print(f"[gold] owner temporal_shape({args.frames}) = frames {frame_count}, latent_t {latent_t_owner}, audio_t {audio_t_owner}; using CLI-shaped latent_t {latent_t} audio_t {audio_t}", flush=True)


    z = zipfile.ZipFile(args.te_gold)
    hidden_f32 = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(-1, TEXT_DIM).astype(np.float32)
    token_ids = [int(x) for x in np.load(io.BytesIO(z.read("token_ids.npy")))]
    S = hidden_f32.shape[0]
    print(f"[gold] TE context {hidden_f32.shape} tokens={token_ids}", flush=True)
    assert S == 7 and token_ids == [64, 8251, 11699, 389, 264, 22360, 10496]

    vnumel = 24 * latent_t * lat_h * lat_w
    anumel = 32 * 2 * audio_t
    init = splitmix64_initial(vnumel + anumel, args.seed)
    x_v = torch.from_numpy(init[:vnumel].reshape(1, 24, latent_t, lat_h, lat_w).copy())
    x_a = torch.from_numpy(init[vnumel:].reshape(1, 32, 2, audio_t).copy())
    print(f"[gold] init rms v={float(x_v.float().pow(2).mean().sqrt()):.6f} a={float(x_a.float().pow(2).mean().sqrt()):.6f}", flush=True)
    np.save(os.path.join(args.out_dir, "init_video.npy"), x_v.numpy())
    np.save(os.path.join(args.out_dir, "init_audio.npy"), x_a.numpy())

    t0 = time.time()
    model_patcher = comfy.sd.load_diffusion_model(CKPT_DIT, model_options={"dtype": torch.bfloat16})
    print(f"[gold] DiT loaded {time.time()-t0:.1f}s", flush=True)
    model = model_patcher.model
    ms = model.model_sampling
    print(f"[gold] shift={ms.shift} audio_shift={ms.audio_shift} audio_scale={model.audio_scale()}", flush=True)

    # conditioning: positive-only (cfg=1.0), text-only T2VA tags all 1.
    tags = torch.ones(S, dtype=torch.int64)
    cond = torch.from_numpy(hidden_f32).unsqueeze(0)   # [1,S,5120] fp32
    positive = [[cond, {"minimax_token_tags": tags}]]

    guider = Guider_Basic(model_patcher)
    guider.set_conds(positive)
    sampler = comfy.samplers.sampler_object("euler")
    # sigmas for steps=1: [1.0, 0.0] (flow; sigma_v(1.0) = 1.0; sigma_a = shift(1)=1.0)
    sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
    print(f"[gold] sampler=euler sigmas={sigmas.tolist()}", flush=True)

    noise = comfy.nested_tensor.NestedTensor((x_v, x_a))
    latent = {"samples": comfy.nested_tensor.NestedTensor((
        torch.zeros([1, 24, latent_t, lat_h, lat_w]),
        torch.zeros([1, 32, 2, audio_t])))}

    first = {}
    orig_predict = guider.predict_noise

    def predict_noise(x, timestep, model_options=None, seed=None):
        model_options = {} if model_options is None else model_options
        out = orig_predict(x, timestep, model_options=model_options, seed=seed)
        if not first:
            print(f"[gold] predict_noise x type={type(x)} shape={tuple(x.shape) if hasattr(x,'shape') else None} out type={type(out)}", flush=True)
            # x is the flat packed tensor [1, rows, dims] (video rows then audio rows)
            xv, xa = x, None
            ov, oa = out, None
            if hasattr(out, "tensors"):
                ov, oa = out.tensors[0], out.tensors[1]
            first["x_packed"] = xv.float().cpu().clone()
            first["v_packed"] = ov.float().cpu().clone()
            if xa is not None:
                first["x_a"] = xa.float().cpu().clone()
            if oa is not None:
                first["v_a"] = oa.float().cpu().clone()
            first["timestep"] = timestep.float().cpu().clone()
        return out
    guider.predict_noise = predict_noise

    traj = []
    def callback(step, denoised, x, total_steps):
        try:
            xv, xa = x.unbind()
            traj.append({"step": int(step), "x_v_rms": float(xv.float().pow(2).mean().sqrt()),
                         "x_a_rms": float(xa.float().pow(2).mean().sqrt())})
        except Exception:
            pass

    t0 = time.time()
    samples = guider.sample(noise, latent["samples"], sampler, sigmas, seed=args.seed, callback=callback)
    print(f"[gold] sample {time.time()-t0:.1f}s", flush=True)
    xv, xa = samples.unbind()
    print(f"[gold] final latent rms v={float(xv.float().pow(2).mean().sqrt()):.6f} a={float(xa.float().pow(2).mean().sqrt()):.6f}", flush=True)
    np.save(os.path.join(args.out_dir, "final_video_latent.npy"), xv.float().cpu().numpy())
    np.save(os.path.join(args.out_dir, "final_audio_latent.npy"), xa.float().cpu().numpy())
    for k in ("x_packed", "v_packed", "timestep"):
        if k in first:
            np.save(os.path.join(args.out_dir, f"step0_{k}.npy"), first[k].numpy())
    json.dump({"traj": traj, "sigmas": sigmas.tolist(), "frame_count": frame_count,
               "latent_t": latent_t, "audio_t": audio_t, "lat_h": lat_h, "lat_w": lat_w,
               "seed": args.seed, "audio_scale": float(model.audio_scale())},
              open(os.path.join(args.out_dir, "gold_meta.json"), "w"))
    if args.no_decode:
        return

    # --- decode: video VAE (fp16 checkpoint) + audio VAE (fp32) via owner comfy.sd.VAE ---
    t0 = time.time()
    vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)
    vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)
    with torch.no_grad():
        frames = vvae.decode(xv.to(device=mm.vae_device(), dtype=torch.float32))
    print(f"[gold] video decode {time.time()-t0:.1f}s shape {tuple(frames.shape)}", flush=True)
    fr = frames.clamp(0, 1).float().cpu().numpy()
    np.save(os.path.join(args.out_dir, "video_pixels.npy"), fr)
    t0 = time.time()
    asd, amd = comfy.utils.load_torch_file(AUDIO_VAE, safe_load=True, return_metadata=True)
    avae = comfy.sd.VAE(sd=asd, metadata=amd, device=mm.vae_device(), dtype=torch.float32)
    with torch.no_grad():
        audio_out = avae.decode(xa.to(device=mm.vae_device(), dtype=torch.float32))
    print(f"[gold] audio decode {time.time()-t0:.1f}s shape {tuple(audio_out.shape)}", flush=True)
    np.save(os.path.join(args.out_dir, "audio_out.npy"), audio_out.detach().float().cpu().numpy())


if __name__ == "__main__":
    main()
