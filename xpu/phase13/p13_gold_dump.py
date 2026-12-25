#!/usr/bin/env python3
"""Phase-13 diagnostic: dump every gold (ComfyUI MiniMaxH3Model._forward)
intermediate for the Ref2VA scenario, at step0 (sigma=1), so the XPU path can be
compared stage by stage (text refiner, patch proj, layer 0 prologue/qkv/rope,
attention, mlp, ... final layer).

Original code (Apache-2.0).  ComfyUI vendor is imported read-only: we only
attach forward hooks on the loaded modules (no vendor file is modified).
Also dumps the exact declared dtypes of the tensors the vendor code computes
(e.g. whether hidden states are bf16 or f32 on this device) so the XPU path
can mirror them.

Usage:
  p13_gold_dump.py --te-dir te_refs --refs-dir refs --frames 39 --width 512 \
      --height 768 --seed 1 --out-dir /tmp/xuan-xpu-p13/work/gold_dump
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
CKPT_REF2VA = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
               "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
TEXT_DIM = 5120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt", default=CKPT_REF2VA)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="0,1,2,3,4,5,10,20,30,40,45,48,49")
    ap.add_argument("--step", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, VENDOR)
    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    import comfy.samplers
    import comfy.nested_tensor
    import comfy.ops
    import comfy.model_management as mm
    import comfy.quant_ops
    from comfy_extras.nodes_minimax_h3 import temporal_shape
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, Guider_Basic

    torch.set_grad_enabled(False)
    want = set()
    for tok in args.layers.split(","):
        if "-" in tok:
            a, b = tok.split("-"); want.update(range(int(a), int(b) + 1))
        else:
            want.add(int(tok))
    meta = {}

    def save_bf16(name, t):
        # store exactly what the gold tensor is: bf16 bit pattern file (uint16);
        # for f32 tensors store f32 to keep the full precision
        if t.dtype == torch.float32:
            t.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out_dir, name + ".f32"))
            meta[name] = {"shape": list(t.shape), "dtype": "float32"}
        else:
            u = t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()
            u.tofile(os.path.join(args.out_dir, name + ".bf16"))
            meta[name] = {"shape": list(t.shape), "dtype": str(t.dtype)}
        print("[gd] save", name, t.dtype, tuple(t.shape), flush=True)

    def save_f32(name, t):
        a = t.detach().float().cpu().numpy().astype(np.float32)
        a.tofile(os.path.join(args.out_dir, name + ".f32"))
        meta[name] = {"shape": list(t.shape), "dtype": str(t.dtype)}

    # ---- conditioning (same as p9_gold_ref2va) ----
    cond_meta = json.load(open(os.path.join(args.te_dir, "cond_meta.json")))
    Ltext = int(cond_meta["L"])
    cond = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, TEXT_DIM)
    tags = torch.from_numpy(np.fromfile(os.path.join(args.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    frame_count, latent_t, audio_t = temporal_shape(args.frames)
    lat_h, lat_w = args.height // 16, args.width // 16
    refs = torch.load(os.path.join(args.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    latent = {"samples": comfy.nested_tensor.NestedTensor((
        torch.zeros([1, 24, latent_t, lat_h, lat_w]),
        torch.zeros([1, 32, 2, audio_t])))}
    positive = [[cond.unsqueeze(0).float(), {"minimax_token_tags": tags, "minimax_refs": refs}]]

    model_patcher = comfy.sd.load_diffusion_model(args.ckpt, model_options={"dtype": torch.bfloat16})
    guider = Guider_Basic(model_patcher)
    guider.set_conds(positive)
    sampler = comfy.samplers.sampler_object("euler")
    sigmas = comfy.samplers.calculate_sigmas(model_patcher.get_model_object("model_sampling"), "simple", 4).cpu()
    noise = Noise_RandomNoise(args.seed)
    n_samples = noise.generate_noise(latent)
    print("[gd] noise rms", float(n_samples.tensors[0].float().pow(2).mean().sqrt()), flush=True)

    model = model_patcher.model  # MiniMaxH3 wrapper (comfy/model_base.py)
    print("[gd] model type", type(model), flush=True)
    dm = model.diffusion_model
    print("[gd] dm type", type(dm), "dtype", dm.dtype, "blocks", len(dm.blocks), flush=True)

    # save initial x (noise sample the sampler sees)
    nv, na = n_samples.tensors[0].float().cpu(), n_samples.tensors[1].float().cpu()
    np.save(os.path.join(args.out_dir, "noise_v.npy"), nv.numpy())
    np.save(os.path.join(args.out_dir, "noise_a.npy"), na.numpy())
    traj = []
    first = {}

    def callback(step, denoised, x, total_steps):
        traj.append(step)

    orig_predict = guider.predict_noise
    count = {"n": 0}

    def predict_noise(x, timestep, model_options={}, seed=None):
        out = orig_predict(x, timestep, model_options=model_options, seed=seed)
        count["n"] += 1
        if count["n"] == args.step + 1:
            xv, xa = (x[0], x[1]) if isinstance(x, (list, tuple)) or (torch.is_tensor(x) and x.ndim == 1 and x.dtype == torch.object) else (x, None)
            if hasattr(x, "tensors"):
                xv, xa = x.tensors[0], x.tensors[1]
            ov, oa = (out[0], out[1]) if hasattr(out, "tensors") or isinstance(out, (list, tuple)) else (out, None)
            if hasattr(out, "tensors"):
                ov, oa = out.tensors[0], out.tensors[1]
            first["x_v"] = xv.float().cpu().clone()
            first["x_a"] = xa.float().cpu().clone() if xa is not None else None
            first["out_v"] = ov.float().cpu().clone()
            first["out_a"] = oa.float().cpu().clone() if oa is not None else None
            first["timestep"] = timestep.float().cpu().clone()
            torch.save(first, os.path.join(args.out_dir, "step0.pt"))
            print("[gd] captured model eval", args.step, flush=True)
            raise SystemExit(0)
        return out
    guider.predict_noise = predict_noise

    # hooks on the dm (MiniMaxH3Model) to capture packed h and intermediates
    def dm_pre(m, a, k):
        print("[gd] dm pre args", [type(x) for x in a], {k2: (type(v), getattr(v, 'dtype', None)) for k2, v in k.items() if k2 != 'context'}, flush=True)
        if 'context' in k:
            print("[gd] context", type(k['context']), getattr(k['context'], 'dtype', None), getattr(k['context'], 'shape', None), flush=True)
    dm.register_forward_pre_hook(dm_pre, with_kwargs=True)
    # forward args: (x, timestep, context, transformer_options, minimax_payload, ...)
    context = positive[0][0]
    payload = positive[0][1]
    print("[gd] payload keys", list(payload.keys()), flush=True)

    # block hooks
    for i, blk in enumerate(dm.blocks):
        if i >= max(want) + 1:
            break
        def mk(i):
            def h(m, a, k, inp):
                if i not in want:
                    return
                hh = inp["img"] if isinstance(inp, dict) else inp[0]
                save_bf16(f"in_blk{i}", hh)
            return h
        for i2, blk in enumerate(dm.blocks):
            pass
    # (forward hooks attach below with the right signature)
    def block_pre(i):
        def h(m, a, k):
            img = k["img"] if (isinstance(k, dict) and "img" in k) else (a[0] if a else None)
            save_bf16(f"in_blk{i}", img)
        return h
    def block_post(i):
        def h(m, a, k, out):
            save_bf16(f"after_blk{i}", out)
        return h
    for i, blk in enumerate(dm.blocks):
        if i in want or (i + 1) in want:
            blk.register_forward_pre_hook(block_pre(i), with_kwargs=True)
            blk.register_forward_hook(block_post(i), with_kwargs=True)

    def attn_pre(i):
        def h(m, a, k):
            x = k["x"] if (isinstance(k, dict) and "x" in k) else a[0]
            save_bf16(f"attn_in_blk{i}", x)
        return h
    def attn_post(i):
        def h(m, a, k, out):
            save_bf16(f"attn_out_blk{i}", out)
        return h
    for i, blk in enumerate(dm.blocks):
        if i in want:
            blk.attn.register_forward_pre_hook(attn_pre(i), with_kwargs=True)
            blk.attn.register_forward_hook(attn_post(i), with_kwargs=True)
            # NOTE (phase 13b): the mlp hooks MUST NOT reuse the attn dump names
            # (the old code registered attn_pre/attn_post on blk.mlp too, which
            # overwrote attn_in_blk{i}/attn_out_blk{i} with the mlp in/output;
            # that produced the bogus "modulation 2.3x" diagnosis in phase 13).
            def mlp_pre(i):
                def h(m, a, k):
                    save_bf16(f"mlp_in_blk{i}", k.get("x", a[0] if a else None))
                return h
            def mlp_post(i):
                def h(m, a, k, out):
                    save_bf16(f"mlp_out_blk{i}", out)
                return h
            blk.mlp.register_forward_pre_hook(mlp_pre(i), with_kwargs=True)
            blk.mlp.register_forward_hook(mlp_post(i), with_kwargs=True)
            # qkv_proj / out_proj only on layer 0 (big)
            if i == 0:
                blk.attn.qkv_proj.register_forward_hook(lambda m, a, out, i=i: save_bf16(f"qkv_blk{i}", out))
                blk.attn.out_proj.register_forward_hook(lambda m, a, out, i=i: save_f32(f"oproj_out_blk{i}", out))

    # token_refiner hooks: capture condition_proj output and refiner input/output
    dm.condition_proj.register_forward_pre_hook(lambda m, a: save_bf16("cond_proj_in", a[0]))
    dm.condition_proj.register_forward_hook(lambda m, a, out: save_bf16("cond_proj_out", out))
    def refine_pre(m, a, k):
        save_bf16("refiner_in", a[0])
    dm.token_refiner.register_forward_pre_hook(refine_pre, with_kwargs=True)
    dm.token_refiner.register_forward_hook(lambda m, a, out: save_bf16("text_emb", out))
    for bi, rb in enumerate(dm.token_refiner.blocks):
        rb.register_forward_hook(lambda m, a, out, bi=bi: save_bf16(f"refiner_blk{bi}_out", out))
        if bi == 0:
            rb.attn.qkv_proj.register_forward_hook(lambda m, a, out, bi=bi: save_bf16(f"refiner_qkv{bi}", out))
            rb.attn.register_forward_hook(lambda m, a, out, bi=bi: save_bf16(f"refiner_attn{bi}", out))
    # embed: hook _embed_and_pack output
    orig_embed = dm._embed_and_pack
    def embed_hook(*a, **k):
        h = orig_embed(*a, **k)
        save_bf16("packed_h", h)
        return h
    dm._embed_and_pack = embed_hook
    # forward final layer output / modulate input
    def final_pre(m, a, k):
        kk = k if isinstance(k, dict) else {}
        save_bf16("final_in", kk.get("x", a[0] if a else None))
        save_bf16("final_temb", kk.get("t_emb", a[1] if len(a) > 1 else None))
    dm.final_layer.register_forward_pre_hook(final_pre, with_kwargs=True)
    def final_post(m, a, out):
        save_f32("final_out_video", out[0])
        save_f32("final_out_audio", out[1])
    dm.final_layer.register_forward_hook(final_post)

    t0 = time.time()
    try:
        guider.sample(n_samples, latent["samples"], sampler, sigmas, seed=args.seed, callback=callback)
    except SystemExit:
        pass
    print(f"[gd] dumped, elapsed {time.time()-t0:.1f}s", flush=True)
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
