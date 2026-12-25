#!/usr/bin/env python3
"""Phase-85 B2: SDPA backend probe (P84-B design from NIMNIM SDPA-PROBE.md Step 1).

ONE gated run on B70.  Runner-level only: no vendor edit, no p11_run.py change.
  part A	(standalone, tiny)   SDPA on the VAE attention shape (1, 32, 1797, 64) bf16
		-> which kernel does torch 2.15+xpu pick by default, and what does
		   sdpa_kernel([FLASH_ATTENTION, EFFICIENT_ATTENTION]) do?
  part B	(1 temporal chunk)    decode video_latent[:, :, :7] (7 latents = 1 chunk,
		28 tiles / 8 group-forwards) with the same comfy VAE path as
		p11_run.py --stage vae, under torch.profiler(CPU+XPU)
		-> top op/kernel table: SDPA kernel, dequant share, GEMM share, dispatch count.

Outputs a JSON file (--out) and prints a compact summary.  No audio decode.
"""
import argparse, json, os, sys, time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
VIDEO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"


def _top_table(prof, sort_by, limit, key_filter=None):
    rows = []
    try:
        ev = prof.key_averages()
    except Exception as e:
        return [{"error": str(e)}]
    for a in ev:
        name = getattr(a, "key", getattr(a, "name", ""))
        if key_filter and key_filter not in name.lower():
            continue
        rows.append({
            "key": name,
            "count": int(getattr(a, "count", 0)),
            "self_cpu_ms": round(float(getattr(a, "self_cpu_time_total", 0.0)) / 1000.0, 3),
            "cpu_ms": round(float(getattr(a, "cpu_time_total", 0.0)) / 1000.0, 3),
            "self_device_ms": round(float(getattr(a, "self_device_time_total", 0.0)) / 1000.0, 3),
            "device_ms": round(float(getattr(a, "device_time_total", 0.0)) / 1000.0, 3),
        })
    rows.sort(key=lambda r: -(r.get(sort_by) or 0.0))
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents-pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument("--part-a-only", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    out = {"part_a": None, "part_b": None, "meta": {}}
    t0 = time.time()
    torch.manual_seed(0)

    # ---------------- part A: standalone SDPA on the VAE attention shape ----------------
    q = torch.randn(1, 32, 1797, 64, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(1, 32, 1797, 64, dtype=torch.bfloat16, device="xpu")
    v = torch.randn(1, 32, 1797, 64, dtype=torch.bfloat16, device="xpu")

    def run_sdpa(label, ctx=None):
        torch.xpu.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.XPU],
                                    record_shapes=False, profile_memory=False,
                                    with_stack=False) as prof:
            if ctx is None:
                o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            else:
                with ctx:
                    o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            torch.xpu.synchronize()
        rows = _top_table(prof, "self_cpu_ms", 25)
        # filter to attention-ish kernel names too
        attn = _top_table(prof, "self_cpu_ms", 200, key_filter="attention")
        return {"label": label, "n_rows": len(rows), "top": rows, "attention_named": attn}

    pa = {"default": run_sdpa("default"), "tried": []}
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        for names in (["FLASH_ATTENTION"], ["EFFICIENT_ATTENTION"],
                      ["FLASH_ATTENTION", "EFFICIENT_ATTENTION"], ["MATH"]):
            try:
                ctx = sdpa_kernel([getattr(SDPBackend, n) for n in names])
                pa["tried"].append(run_sdpa("+".join(names), ctx=ctx))
            except Exception as e:
                pa["tried"].append({"label": "+".join(names), "error": repr(e)})
    except Exception as e:
        pa["tried"].append({"label": "sdpa_kernel import", "error": repr(e)})
    out["part_a"] = pa

    if args.part_a_only:
        json.dump(out, open(args.out, "w"), indent=1)
        print("[probe] part A only done", flush=True)
        return 0

    # ---------------- part B: one-chunk decode under profiler ----------------
    if not args.skip_part_b:
        lat = torch.load(args.latents_pt, map_location="cpu", weights_only=False)
        x_v = lat["video_latent"]
        z = x_v[:, :, :7].contiguous()  # 7 latents -> 1 temporal chunk (tokens_chunk_size=5, token_drop=3 -> pad 0, 1 chunk)
        print("[probe] video_latent", tuple(x_v.shape), "-> trimmed", tuple(z.shape), flush=True)

        sys.path.insert(0, VENDOR)
        import comfy.sd
        import comfy.utils
        import comfy.model_management as mm
        import comfy.ldm.modules.attention as CATT
        out["meta"]["optimized_attention"] = getattr(CATT.optimized_attention, "__name__", str(CATT.optimized_attention))
        out["meta"]["pytorch_attention_enabled"] = bool(mm.pytorch_attention_enabled())
        out["meta"]["flash_attention_enabled"] = bool(mm.flash_attention_enabled())
        out["meta"]["sage_attention_enabled"] = bool(mm.sage_attention_enabled())
        out["meta"]["xformers_enabled"] = bool(mm.xformers_enabled())
        out["meta"]["ck_attention_enabled"] = bool(mm.comfy_kitchen_attention_enabled())

        vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)
        vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)
        dev = mm.vae_device()
        vlat = z.to(device=dev, dtype=torch.float32)

        # warm-up-free profiling of the single chunk: CPU + XPU activities
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                  torch.profiler.ProfilerActivity.XPU],
                                      record_shapes=False, profile_memory=False,
                                      with_stack=False)
        t = time.time()
        with prof:
            with torch.no_grad():
                frames = vvae.decode(vlat)
            torch.xpu.synchronize()
        dt = time.time() - t
        out["part_b"] = {
            "decode_s": round(dt, 3),
            "frames_shape": list(frames.shape),
            "frames_finite": bool(torch.isfinite(frames).all()),
            "frames_min": float(frames.min()), "frames_max": float(frames.max()),
            "top_self_cpu": _top_table(prof, "self_cpu_ms", 40),
            "top_xpu": _top_table(prof, "device_ms", 40),
            "attention_named": _top_table(prof, "device_ms", 60, key_filter="attention"),
        }
        out["part_b"]["top_xpu"].sort(key=lambda r: -(r.get("device_ms") or 0.0))
        del frames
        torch.xpu.empty_cache() if hasattr(torch.xpu, "empty_cache") else None
        print("[probe] part B decode_s=%.3f shape=%s finite=%s attn_named=%d" % (
            out["part_b"]["decode_s"], out["part_b"]["frames_shape"], out["part_b"]["frames_finite"],
            len(out["part_b"]["attention_named"])), flush=True)
        for r in out["part_b"]["attention_named"][:12]:
            print("[probe]   attn", r, flush=True)

    out["meta"]["wall_s"] = round(time.time() - t0, 2)
    out["meta"]["torch"] = torch.__version__
    out["meta"]["latents_sha256"] = os.popen("sha256sum %s" % args.latents_pt).read().split()[0]
    json.dump(out, open(args.out, "w"), indent=1)
    print("[probe] done wall=%.1fs -> %s" % (out["meta"]["wall_s"], args.out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
