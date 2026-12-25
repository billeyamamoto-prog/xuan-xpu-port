#!/usr/bin/env python3
"""Phase-13b: gold hook probe for the Ref2VA modulation (adaln) path.

Attaches hooks on the ComfyUI MiniMaxH3Model for the same Ref2VA step0
(scene of phase 9/13) and dumps, for layer 0 (and optionally others):
  * DiTBlock.forward inputs: x (the block input), t_emb [M, 8] f32,
    mod_segments (the list of (a, b, mod_row) triples as Python objects),
    rope_freqs shape/dtype;
  * the 6 tensors returned by adaln_proj(t_emb) (shift_msa, scale_msa,
    gate_msa, shift_mlp, scale_mlp, gate_mlp) -- these are [M*3, H] bf16
    (expand=6, modalities=3);
  * h = _mod_scale_shift(norm1(x), shift_msa, scale_msa, mod_segments) --
    the attention module input;
  * the attention module output (before the gated residual);
  * x after the gated residual (attention branch), and the block output.
Also captures the raw adaln_proj.linear weight/bias and the
adaln_t_table (used by curve lookup).

Original code (Apache-2.0); ComfyUI vendor imported read-only (hooks only).
Usage: p13b_adaln_probe.py --te-dir ... --refs-dir ... --out-dir adaln_gold
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys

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
    ap.add_argument("--layers", default="0")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    want = set(int(x) for x in args.layers.split(","))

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
    meta = {}

    def save_bf16(name, t):
        if t.dtype == torch.float32:
            t.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out_dir, name + ".f32"))
            meta[name] = {"shape": list(t.shape), "dtype": "float32"}
        else:
            u = t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()
            u.tofile(os.path.join(args.out_dir, name + ".bf16"))
            meta[name] = {"shape": list(t.shape), "dtype": str(t.dtype)}

    def save_f32(name, t):
        t.detach().float().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out_dir, name + ".f32"))
        meta[name] = {"shape": list(t.shape), "dtype": str(t.dtype)}

    def save_json(name, obj):
        json.dump(obj, open(os.path.join(args.out_dir, name + ".json"), "w"), indent=1, default=str)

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

    dm = model_patcher.model.diffusion_model
    print("[ap] dm", type(dm), "blocks", len(dm.blocks), "use_adaln_curves", dm.use_adaln_curves, flush=True)
    save_json("adaln_dims", {"use_adaln_curves": bool(dm.use_adaln_curves), "num_layers": len(dm.blocks),
                             "adaln_t_table_shape": list(getattr(dm, "adaln_t_table", torch.empty(0)).shape),
                             "time_embedder": hasattr(dm, "time_embedder")})
    if getattr(dm, "adaln_t_table", None) is not None:
        save_f32("adaln_t_table", dm.adaln_t_table)
    # adaln weights of layer 0
    for nm in ("adaln_proj.linear.weight", "adaln_proj.linear.bias"):
        t = dm.blocks[0].adaln_proj.linear.weight if nm.endswith("weight") else dm.blocks[0].adaln_proj.linear.bias
        save_bf16(f"L0_{nm.replace('.', '_')}", t)
    save_bf16("L0_norm1_weight", dm.blocks[0].norm1.weight)
    save_bf16("L0_norm2_weight", dm.blocks[0].norm2.weight)

    # ---- hooks on layer 0 (and wanted layers) ----
    state = {"done": False}

    def block_pre(m, a, k):
        i = None
        if isinstance(k, dict):
            for kw in ("x", "img", "t_emb", "mod_segments", "rope_freqs"):
                if kw in k:
                    pass
        # get layer index by identity
        for idx, blk in enumerate(dm.blocks):
            if blk is m:
                i = idx
                break
        if i not in want:
            return
        x = k.get("x", a[0] if a else None)
        t_emb = k.get("t_emb", a[1] if len(a) > 1 else None)
        mod_segments = k.get("mod_segments", a[2] if len(a) > 2 else None)
        save_bf16(f"L{i}_block_in_x", x)
        save_f32(f"L{i}_t_emb", t_emb)
        save_json(f"L{i}_mod_segments", [[int(s[0]), int(s[1]), int(s[2])] for s in mod_segments])
        rf = k.get("rope_freqs", a[3] if len(a) > 3 else None)
        meta[f"L{i}_rope_freqs"] = {"shape": list(rf.shape) if rf is not None else None, "dtype": str(rf.dtype) if rf is not None else None}
        print(f"[ap] block{i} pre: x {tuple(x.shape)} {x.dtype} t_emb {tuple(t_emb.shape)} {t_emb.dtype} nsegs {len(mod_segments)}", flush=True)

    def block_post(m, a, k, out):
        for idx, blk in enumerate(dm.blocks):
            if blk is m:
                i = idx
                break
        if i not in want:
            return
        save_bf16(f"L{i}_block_out", out)
        print(f"[ap] block{i} out {tuple(out.shape)} {out.dtype}", flush=True)

    def adaln_pre(m, a, k):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.adaln_proj is m:
                i = idx
                break
        if i not in want:
            return
        x = k.get("t_emb", a[0] if a else None)
        save_f32(f"L{i}_adaln_in_t_emb", x)
        print(f"[ap] adaln{i} pre t_emb {tuple(x.shape)} {x.dtype} min {float(x.min())} max {float(x.max())}", flush=True)

    def adaln_post(m, a, out):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.adaln_proj is m:
                i = idx
                break
        if i not in want:
            return
        print(f"[ap] adaln{i} out: {len(out)} tensors", [tuple(o.shape) for o in out], [str(o.dtype) for o in out], flush=True)
        for j, o in enumerate(out):
            save_bf16(f"L{i}_adaln_out_{j}", o)
        save_json(f"L{i}_adaln_out_meta", {"n": len(out), "shapes": [list(o.shape) for o in out], "dtypes": [str(o.dtype) for o in out]})

    def norm1_pre(m, a, k):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.norm1 is m:
                i = idx
                break
        if i not in want:
            return
        save_bf16(f"L{i}_norm1_in", k.get("input", a[0] if a else None))

    def norm1_post(m, a, k, out):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.norm1 is m:
                i = idx
                break
        if i not in want:
            return
        save_bf16(f"L{i}_norm1_out", out)

    for i, blk in enumerate(dm.blocks):
        if i not in want:
            continue
        blk.register_forward_pre_hook(block_pre, with_kwargs=True)
        blk.register_forward_hook(block_post, with_kwargs=True)
        blk.adaln_proj.register_forward_pre_hook(adaln_pre, with_kwargs=True)
        blk.adaln_proj.register_forward_hook(adaln_post)
        blk.norm1.register_forward_pre_hook(norm1_pre, with_kwargs=True)
        blk.norm1.register_forward_hook(norm1_post, with_kwargs=True)

    # also capture attn module input/output for layer 0
    def attn_pre(m, a, k):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.attn is m:
                i = idx
                break
        if i not in want:
            return
        save_bf16(f"L{i}_attn_module_in", k.get("x", a[0] if a else None))

    def attn_post(m, a, k, out):
        i = None
        for idx, blk in enumerate(dm.blocks):
            if blk.attn is m:
                i = idx
                break
        if i not in want:
            return
        save_bf16(f"L{i}_attn_module_out", out)

    for i, blk in enumerate(dm.blocks):
        if i in want:
            blk.attn.register_forward_pre_hook(attn_pre, with_kwargs=True)
            blk.attn.register_forward_hook(attn_post, with_kwargs=True)
            # the MLP input (the modulated norm2 value) for the same layer
            def mlp_pre(m, a, k, i=i):
                save_bf16(f"L{i}_mlp_in", k.get("x", a[0] if a else None))
            blk.mlp.register_forward_pre_hook(mlp_pre, with_kwargs=True)

    # stop after the first model evaluation (step0)
    orig_predict = guider.predict_noise
    count = {"n": 0}

    def predict_noise(x, timestep, model_options={}, seed=None):
        out = orig_predict(x, timestep, model_options=model_options, seed=seed)
        count["n"] += 1
        if count["n"] >= 1:
            print("[ap] step0 done", flush=True)
            raise SystemExit(0)
        return out
    guider.predict_noise = predict_noise

    try:
        guider.sample(n_samples, latent["samples"], sampler, sigmas, seed=args.seed, callback=lambda *a, **k: None)
    except SystemExit:
        pass
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)
    print("[ap] wrote", sorted(os.listdir(args.out_dir)), flush=True)


if __name__ == "__main__":
    main()
