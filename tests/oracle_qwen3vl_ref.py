#!/usr/bin/env python3
"""PyTorch/ComfyUI Reference Oracle for Wave 2 (3): Qwen3-VL 32B INT8 ConvRot.

Modes:
  1. Default (GPU Oracle, run on R9700 mainline once GPU is free):
     Loads qwen3vl_32b_minimax_h3_int8_convrot.safetensors (strictly rejects INT4),
     encodes bench_deng_prompt_en.txt + 3 reference PNGs, records cold/warm latency
     and peak VRAM, exports build/ref_qwen3vl_deng_3ref.safetensors, and frees GPU.
  2. --dry-run --out <path> (Pure CPU, zero GPU touch):
     Verifies all input files + 1,602-tensor INT8 ConvRot safetensors header,
     writes synthetic reference .safetensors matching exact schema, and read-back asserts.
"""
from __future__ import annotations

import os
import argparse
import gc
import json
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file

COMFY_ROOT = os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI"))
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = Path(
    os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
)
DEFAULT_PROMPT = REPO_ROOT / "tests/fixtures/bench_deng_prompt_en.txt"
DEFAULT_REFS = [
    (Path(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input"))) / "bench_deng_ref1.png"),
    (Path(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input"))) / "bench_ship_ref2.png"),
    (Path(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input"))) / "bench_banner_ref3.png"),
]
DEFAULT_OUT = REPO_ROOT / "build/ref_qwen3vl_deng_3ref.safetensors"

EXPECTED_TENSOR_COUNT = 1602
HIDDEN_SIZE = 5120
IMAGE_PAD_ID = 151655
VIDEO_PAD_ID = 151656
VISION_START_ID = 151652
VISION_END_ID = 151653

REQUIRED_META_KEYS = ("cold_ms", "warm_ms", "peak_vram_mib", "seq_len")


def load_rgb_image_f32(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Missing reference image: {path}")
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()  # [1, H, W, 3]


def verify_inputs_and_model_header(model_path: Path, prompt_path: Path, ref_paths: List[Path]) -> str:
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Missing prompt fixture: {prompt_path}")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    if not prompt_text.strip():
        raise ValueError(f"Empty prompt fixture: {prompt_path}")

    for rp in ref_paths:
        if not rp.is_file():
            raise FileNotFoundError(f"Missing reference image: {rp}")
        with Image.open(rp) as im:
            w, h = ImageOps.exif_transpose(im).size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions {w}x{h} for {rp}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Missing Qwen3-VL model: {model_path}")
    if "int4" in model_path.name.lower():
        raise ValueError(f"INT4 checkpoint strictly forbidden: {model_path}")

    with model_path.open("rb") as fp:
        hdr_len_bytes = fp.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {model_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))

    tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]
    if len(tensor_keys) != EXPECTED_TENSOR_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_TENSOR_COUNT} tensors in {model_path.name}, got {len(tensor_keys)}"
        )

    # Inspect one comfy_quant entry on CPU to guarantee INT8 ConvRot and reject INT4
    qkey = "model.layers.0.self_attn.q_proj.comfy_quant"
    if qkey not in hdr:
        raise AssertionError(f"Missing {qkey} in {model_path.name}")
    q_off0, q_off1 = hdr[qkey]["data_offsets"]
    with model_path.open("rb") as fp:
        fp.seek(8 + hdr_len + q_off0)
        q_meta = json.loads(fp.read(q_off1 - q_off0).decode("utf-8"))
    q_fmt = str(q_meta.get("format", "")).lower()
    if "int4" in q_fmt or "int8" not in q_fmt:
        raise ValueError(f"Forbidden or unexpected quantization format {q_fmt!r} in {model_path.name}")

    return prompt_text


def validate_ref_safetensors(out_path: Path) -> Dict[str, str]:
    if not out_path.is_file():
        raise FileNotFoundError(f"Reference output missing: {out_path}")
    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        md = f.metadata() or {}
        for mk in REQUIRED_META_KEYS:
            if mk not in md:
                raise AssertionError(f"Missing metadata key {mk!r} in {out_path}")
        seq_len = int(md["seq_len"])
        assert seq_len > 0, f"Invalid seq_len={seq_len}"
        assert float(md["cold_ms"]) >= 0.0
        assert float(md["warm_ms"]) >= 0.0
        assert float(md["peak_vram_mib"]) >= 0.0

        expected_keys = {"input_ids", "token_tags", "position_ids", "text_embeds"}
        actual_keys = set(f.keys())
        if actual_keys != expected_keys:
            raise AssertionError(f"Key mismatch: got {sorted(actual_keys)}, expected {sorted(expected_keys)}")

        input_ids = f.get_tensor("input_ids")
        token_tags = f.get_tensor("token_tags")
        position_ids = f.get_tensor("position_ids")
        text_embeds = f.get_tensor("text_embeds")

        assert input_ids.dtype == torch.int32 and input_ids.shape == (seq_len,), (
            f"Bad input_ids: {input_ids.dtype} {tuple(input_ids.shape)}"
        )
        assert token_tags.dtype == torch.int32 and token_tags.shape == (seq_len,), (
            f"Bad token_tags: {token_tags.dtype} {tuple(token_tags.shape)}"
        )
        assert position_ids.dtype == torch.int64 and position_ids.shape == (3, seq_len), (
            f"Bad position_ids: {position_ids.dtype} {tuple(position_ids.shape)}"
        )
        assert text_embeds.dtype == torch.bfloat16 and text_embeds.shape == (seq_len, HIDDEN_SIZE), (
            f"Bad text_embeds: {text_embeds.dtype} {tuple(text_embeds.shape)}"
        )
        assert torch.isfinite(text_embeds.float()).all(), "Non-finite values in text_embeds"
    return md


def build_expanded_ids_tags_mrope(entries: list) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)
    from comfy.text_encoders.minimax import process_video_block, token_tags_from_embeds_info
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images, qwen2vl_mrope_position_ids

    expanded_ids: List[int] = []
    embeds_info: List[dict] = []
    for tok_item, _ in entries:
        if isinstance(tok_item, int):
            expanded_ids.append(int(tok_item))
        else:
            is_vid = bool(tok_item.get("minimax_video_block", False))
            pad_id = VIDEO_PAD_ID if is_vid else IMAGE_PAD_ID
            if is_vid:
                _, grid = process_video_block(tok_item["data"])
            else:
                _, grid = process_qwen2vl_images(
                    tok_item["data"],
                    patch_size=16,
                    image_mean=[0.5, 0.5, 0.5],
                    image_std=[0.5, 0.5, 0.5],
                )
            merged_len = int(grid[0, 0].item() * grid[0, 1].item() * grid[0, 2].item()) // 4
            embeds_info.append({
                "type": "image",
                "index": len(expanded_ids),
                "size": merged_len,
                "extra": {"grid": grid},
            })
            expanded_ids.extend([pad_id] * merged_len)

    seq_len = len(expanded_ids)
    input_ids = torch.tensor(expanded_ids, dtype=torch.int32)
    token_tags = token_tags_from_embeds_info(seq_len, embeds_info).to(torch.int32).contiguous()
    if embeds_info:
        pos = qwen2vl_mrope_position_ids(embeds_info, seq_len, "cpu")
        if pos.ndim == 3 and pos.shape[1] == 1:
            pos = pos[:, 0, :]
        position_ids = pos.to(torch.int64).contiguous()
    else:
        arange_l = torch.arange(seq_len, dtype=torch.int64)
        position_ids = arange_l.unsqueeze(0).expand(3, seq_len).contiguous()
    return input_ids, token_tags, position_ids


def run_dry_run(args: argparse.Namespace) -> None:
    prompt_text = verify_inputs_and_model_header(args.model, args.prompt, args.refs)
    seq_len = 32
    gen = torch.Generator(device="cpu").manual_seed(20261217)
    input_ids = torch.full((seq_len,), 100, dtype=torch.int32)
    input_ids[2] = VISION_START_ID
    input_ids[3:7] = IMAGE_PAD_ID
    input_ids[7] = VISION_END_ID
    token_tags = torch.ones((seq_len,), dtype=torch.int32)
    token_tags[2:8] = 0
    position_ids = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).repeat(3, 1).contiguous()
    text_embeds = torch.randn((seq_len, HIDDEN_SIZE), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    metadata = {
        "cold_ms": "0.000",
        "warm_ms": "0.000",
        "peak_vram_mib": "0.00",
        "seq_len": str(seq_len),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "input_ids": input_ids,
            "token_tags": token_tags,
            "position_ids": position_ids,
            "text_embeds": text_embeds,
        },
        str(args.out),
        metadata=metadata,
    )
    md = validate_ref_safetensors(args.out)
    print(
        f"[DRY-RUN OK] model={args.model.name} tensors={EXPECTED_TENSOR_COUNT} "
        f"prompt_chars={len(prompt_text)} refs={len(args.refs)} out={args.out} "
        f"seq_len={md['seq_len']} (pure CPU, zero GPU touch)",
        flush=True,
    )


def free_gpu(comfy_mm) -> None:
    comfy_mm.unload_all_models()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    comfy_mm.soft_empty_cache(True)


@torch.inference_mode()
def run_gpu_oracle(args: argparse.Namespace) -> None:
    prompt_text = verify_inputs_and_model_header(args.model, args.prompt, args.refs)
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)

    import comfy.model_management as comfy_mm
    import comfy.sd

    if not torch.cuda.is_available():
        raise RuntimeError("GPU Oracle requires ROCm/CUDA device, but torch.cuda.is_available() is False")

    free_gpu(comfy_mm)
    dev = torch.device("cuda:0")
    ref_tensors = [load_rgb_image_f32(p) for p in args.refs]
    ref_items = [{"type": "image", "data": r} for r in ref_tensors]

    print(f"=== [Qwen3-VL 32B INT8 Oracle] Loading {args.model.name} ===", flush=True)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    t_cold0 = time.perf_counter()

    clip = comfy.sd.load_clip(
        ckpt_paths=[str(args.model)],
        clip_type=comfy.sd.CLIPType.MINIMAX,
    )
    tokens = clip.tokenize(prompt_text, minimax_ref_items=ref_items)
    entries = tokens["qwen3vl_32b"][0]
    cond = clip.encode_from_tokens_scheduled(tokens)
    torch.cuda.synchronize(dev)
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    warm_times: List[float] = []
    for _ in range(args.warm_iters):
        torch.cuda.synchronize(dev)
        tw0 = time.perf_counter()
        cond = clip.encode_from_tokens_scheduled(tokens)
        torch.cuda.synchronize(dev)
        warm_times.append((time.perf_counter() - tw0) * 1000.0)
    warm_ms = float(np.median(warm_times)) if warm_times else cold_ms
    peak_vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

    raw_te = cond[0][0]
    if raw_te.ndim == 3 and raw_te.shape[0] == 1:
        raw_te = raw_te[0]
    text_embeds = raw_te.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    input_ids, token_tags, position_ids = build_expanded_ids_tags_mrope(entries)
    cond_meta = cond[0][1] if len(cond[0]) > 1 and isinstance(cond[0][1], dict) else {}
    if "minimax_token_tags" in cond_meta and cond_meta["minimax_token_tags"] is not None:
        rt_tags = cond_meta["minimax_token_tags"]
        if rt_tags.ndim == 2 and rt_tags.shape[0] == 1:
            rt_tags = rt_tags[0]
        rt_tags_cpu = rt_tags.detach().to(device="cpu", dtype=torch.int32).contiguous()
        assert torch.equal(token_tags, rt_tags_cpu), "Mismatch between runtime minimax_token_tags and entries tags"

    seq_len = int(text_embeds.shape[0])
    assert input_ids.shape == (seq_len,), f"input_ids {input_ids.shape} != ({seq_len},)"

    del clip, tokens, cond, raw_te, ref_tensors, ref_items
    free_gpu(comfy_mm)

    metadata = {
        "cold_ms": f"{cold_ms:.3f}",
        "warm_ms": f"{warm_ms:.3f}",
        "peak_vram_mib": f"{peak_vram_mib:.2f}",
        "seq_len": str(seq_len),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "input_ids": input_ids,
            "token_tags": token_tags,
            "position_ids": position_ids,
            "text_embeds": text_embeds,
        },
        str(args.out),
        metadata=metadata,
    )
    validate_ref_safetensors(args.out)
    print(
        f"[ORACLE OK] out={args.out} seq_len={seq_len} "
        f"cold_ms={cold_ms:.2f} warm_ms={warm_ms:.2f} peak_vram_mib={peak_vram_mib:.2f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen3-VL 32B INT8 ComfyUI Reference Oracle")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--refs", type=Path, nargs="+", default=DEFAULT_REFS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--warm-iters", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="Pure CPU check + synthetic schema export")
    args = ap.parse_args()
    if args.dry_run:
        run_dry_run(args)
    else:
        run_gpu_oracle(args)


if __name__ == "__main__":
    main()
