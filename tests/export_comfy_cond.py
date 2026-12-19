#!/usr/bin/env python3
"""Export ComfyUI MiniMax-H3 conditioning packages (cond_in.safetensors) for P1-D.

Strictly conforms to PARALLEL_PLAN.md §2.1 & src/models/h3/h3_cond_io.hpp:
  - --stage 544p:
      Encodes prompt + 3 reference images via Qwen3-VL (int8_convrot) + Video VAE (fp16),
      unloading each encoder immediately after moving outputs to CPU to prevent VRAM OOM.
      Generates build/cond_544p_s20261215.safetensors (steps=20, denoise=1.0, dense_steps=4,
      spark_topk=0.20, lock_audio=0).
  - --stage 1088p --stage1-latent <latent_544p.safetensors>:
      Upscales Stage-1 video latent 2x via minimax_h3_latent_upscaler_3d_bf16.safetensors
      (to 1920x1088 -> [1, 24, 37, 68, 120]), preserves Stage-1 audio_init with lock_audio=1,
      reuses Stage-1 text_embeds/cond_video_* if --stage1-cond is given (or encodes fresh),
      and outputs build/cond_1088p_s20261215.safetensors (steps=4, denoise=0.50, dense_steps=1,
      spark_topk=0.20, lock_audio=1).
  - --dry-run:
      Pure-CPU validation (zero GPU touch): checks prompt & asset existence, parses prompt,
      synthesizes small CPU tensors, writes .safetensors, and read-back asserts every §2.1
      tensor key, dtype, shape, finiteness, and __metadata__ entry.
"""

from __future__ import annotations

import os
import argparse
import gc
import importlib.util
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file

COMFY_ROOT = os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI"))
UPSCALE_NODE_DIR = os.path.join(os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI")), "custom_nodes/Comfyui_Minimax_h3_latent_Upscaler")

DEFAULT_PROMPT_FILE = str(Path(__file__).resolve().parent.parent / "tests/fixtures/bench_deng_prompt_en.txt")
DEFAULT_REF_IMAGES = [
    os.path.join(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input")), "bench_deng_ref1.png"),
    os.path.join(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input")), "bench_ship_ref2.png"),
    os.path.join(os.environ.get("H3_INPUT_DIR", os.path.expanduser("~/ComfyUI/input")), "bench_banner_ref3.png"),
]
DEFAULT_QWEN_MODEL = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
DEFAULT_VIDEO_VAE = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "vae/minimax_h3_video_vae_fp16.safetensors")
DEFAULT_UPSCALER_MODEL = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors")

# Segment kind codes per PARALLEL_PLAN.md §2.1:
# 0=text, 1=ref_img/cond_video, 2=ref_audio, 3=audio, 4=video
KIND_TEXT = 0
KIND_COND_VIDEO = 1
KIND_REF_AUDIO = 2
KIND_AUDIO = 3
KIND_VIDEO = 4

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
CANVAS_MULTIPLE = 32
FPS = 24
AUDIO_LATENT_FPS = 40

REQUIRED_METADATA_KEYS = (
    "seed",
    "steps",
    "denoise",
    "shift_v",
    "shift_a",
    "dense_steps",
    "spark_topk",
    "lock_audio",
    "num_cond_videos",
    "orig_t",
    "orig_h",
    "orig_w",
    "stage",
)


def align_frame_count(length: int) -> int:
    n = max(5, int(length))
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length: int) -> Tuple[int, int, int]:
    frame_count = align_frame_count(length)
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def compute_match_ref_size(img_w: int, img_h: int, target_w: int, target_h: int) -> Tuple[int, int]:
    scale = min(1.0, math.sqrt((target_w * target_h) / float(img_w * img_h)))
    tw = max(CANVAS_MULTIPLE, round(img_w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, round(img_h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return tw, th


def build_simple_sigmas(steps: int, denoise: float, shift_v: float, timesteps: int = 1000) -> torch.Tensor:
    """Exact replica of ComfyUI ModelSamplingDiscreteFlow + BasicScheduler('simple')."""
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    if not (0.0 < denoise <= 1.0):
        raise ValueError(f"denoise must be in (0, 1], got {denoise}")

    ts = torch.arange(1, timesteps + 1, dtype=torch.float64) / float(timesteps)
    table = (shift_v * ts / (1.0 + (shift_v - 1.0) * ts)).to(torch.float32)

    if denoise >= 0.9999:
        total_steps = steps
    else:
        total_steps = int(steps / denoise)
        if total_steps <= 0:
            raise ValueError(f"Invalid total_steps={total_steps} from steps={steps}, denoise={denoise}")

    ss = len(table) / float(total_steps)
    sigs = [float(table[-(1 + int(x * ss))].item()) for x in range(total_steps)] + [0.0]
    if denoise < 0.9999:
        sigs = sigs[-(steps + 1) :]
    return torch.tensor(sigs, dtype=torch.float32)


def prepare_av_noise(
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    seed: int,
    lock_audio: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ComfyUI RandomNoise(seed) over NestedTensor((video, audio))."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    video_noise = torch.randn(tuple(video_shape), dtype=torch.float32, generator=gen, device="cpu")
    audio_noise = torch.randn(tuple(audio_shape), dtype=torch.float32, generator=gen, device="cpu")
    if lock_audio:
        audio_noise.zero_()
    return video_noise.contiguous(), audio_noise.contiguous()


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    area = math.sqrt(h * w)
    h_ax = _axis_from_sqrt_area(h, 2, area)
    w_ax = _axis_from_sqrt_area(w, 2, area)
    hh, ww = torch.meshgrid(h_ax, w_ax, indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), w_ax


def _video_t_spans(n: int) -> List[float]:
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _audio_grid(cursor: float, t: int, w_low: float, w_high: float) -> torch.Tensor:
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt: int, frame: torch.Tensor, cursor: float) -> torch.Tensor:
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def build_h3_packed_layout(
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    cond_video_shapes: Sequence[Sequence[int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU replica of ComfyUI PackedLayout for ref2va.

    Returns:
      position_ids: F64 [S, 3]
      segments:     I32 [n_seg, 4] rows of [start, stop, kind_code, sub_index]
    """
    lat_h_pad = latent_h + (latent_h % 2)
    lat_w_pad = latent_w + (latent_w % 2)
    frame, w_grid = _frame_grid(lat_h_pad, lat_w_pad)
    target_audio_w = (float(w_grid[0]), float(w_grid[-1]))

    pos_list: List[torch.Tensor] = []
    seg_rows: List[List[int]] = []
    off = 0

    # 1. Text segment
    g_txt = torch.zeros(text_len, 3, dtype=torch.float64)
    g_txt[:, 0] = torch.arange(text_len, dtype=torch.float64)
    pos_list.append(g_txt)
    seg_rows.append([off, off + text_len, KIND_TEXT, 0])
    off += text_len

    # 2. Reference image / condition video segments
    cursor = float(text_len)
    for idx, cshape in enumerate(cond_video_shapes):
        # cshape: [1, 24, Tc, Hc, Wc]
        tc, hc, wc = int(cshape[2]), int(cshape[3]), int(cshape[4])
        hc_pad = hc + (hc % 2)
        wc_pad = wc + (wc % 2)
        r_frame, _ = _frame_grid(hc_pad, wc_pad)
        if tc == 1:
            n = r_frame.shape[0]
            g_ref = torch.empty(n, 3, dtype=torch.float64)
            g_ref[:, 0] = cursor
            g_ref[:, 1:] = r_frame
            cursor += 1.0
        else:
            n = tc * r_frame.shape[0]
            g_ref = _video_grid(tc, r_frame, cursor)
            cursor += sum(_video_t_spans(tc))
        pos_list.append(g_ref)
        seg_rows.append([off, off + n, KIND_COND_VIDEO, idx])
        off += n

    # 3. Target audio segment
    if audio_t > 0:
        n_aud = audio_t * 2
        pos_list.append(_audio_grid(cursor, audio_t, *target_audio_w))
        seg_rows.append([off, off + n_aud, KIND_AUDIO, 0])
        off += n_aud

    # 4. Target video segment
    n_vid = latent_t * frame.shape[0]
    pos_list.append(_video_grid(latent_t, frame, cursor))
    seg_rows.append([off, off + n_vid, KIND_VIDEO, 0])
    off += n_vid

    position_ids = torch.cat(pos_list, dim=0).contiguous()
    segments = torch.tensor(seg_rows, dtype=torch.int32).contiguous()
    assert position_ids.shape == (off, 3)
    return position_ids, segments


def parse_and_verify_prompt(prompt_file: Path, num_refs: int) -> Tuple[str, List[int]]:
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    text = prompt_file.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Prompt file is empty: {prompt_file}")
    pic_refs = sorted({int(m) for m in re.findall(r"<Picture\s+(\d+)>", text)})
    for idx in pic_refs:
        if idx < 1 or idx > num_refs:
            raise ValueError(
                f"Prompt references <Picture {idx}>, but {num_refs} reference image(s) were supplied"
            )
    return text, pic_refs


def load_pil_rgb_tensor(img_path: Path) -> torch.Tensor:
    if not img_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {img_path}")
    with Image.open(img_path) as im:
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()  # [1, H, W, 3]


def inspect_image_size(img_path: Path) -> Tuple[int, int]:
    if not img_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {img_path}")
    with Image.open(img_path) as im:
        im_t = ImageOps.exif_transpose(im)
        return im_t.size  # (W, H)


def validate_cond_safetensors(path: Path, expected_stage: Optional[str] = None) -> Dict[str, str]:
    """Strict read-back validation matching PARALLEL_PLAN.md §2.1 & H3CondIO::load_cond_in."""
    if not path.is_file():
        raise FileNotFoundError(f"Exported cond_in file missing: {path}")

    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = f.metadata() or {}
        for mk in REQUIRED_METADATA_KEYS:
            if mk not in md:
                raise AssertionError(f"Missing required __metadata__ key: {mk}")

        if expected_stage is not None and md["stage"] != expected_stage:
            raise AssertionError(f"Metadata stage={md['stage']!r}, expected {expected_stage!r}")
        if md["lock_audio"] not in ("0", "1"):
            raise AssertionError(f"Metadata lock_audio must be '0' or '1', got {md['lock_audio']!r}")

        steps = int(md["steps"])
        denoise = float(md["denoise"])
        lock_audio = md["lock_audio"] == "1"
        num_cond = int(md["num_cond_videos"])
        orig_t = int(md["orig_t"])
        orig_h = int(md["orig_h"])
        orig_w = int(md["orig_w"])

        keys = set(f.keys())
        base_req = {"text_embeds", "video_noise", "audio_noise", "position_ids", "segments", "sigmas"}
        missing = base_req - keys
        if missing:
            raise AssertionError(f"Missing required tensor keys: {sorted(missing)}")

        te = f.get_tensor("text_embeds")
        assert te.dtype == torch.bfloat16, f"text_embeds dtype={te.dtype}, expected BF16"
        assert te.ndim == 2 and te.shape[1] in (5120, 5376) and te.shape[0] > 0, (
            f"Invalid text_embeds shape {tuple(te.shape)}"
        )
        assert torch.isfinite(te.float()).all(), "Non-finite values in text_embeds"

        if "text_token_tags" in keys:
            tags = f.get_tensor("text_token_tags")
            assert tags.dtype == torch.int32 and tags.shape == (te.shape[0],), (
                f"Invalid text_token_tags {tags.dtype} {tuple(tags.shape)}"
            )

        vn = f.get_tensor("video_noise")
        assert vn.dtype == torch.float32 and vn.shape == (1, 24, orig_t, orig_h, orig_w), (
            f"video_noise mismatch: {vn.dtype} {tuple(vn.shape)} vs (1,24,{orig_t},{orig_h},{orig_w})"
        )
        assert torch.isfinite(vn).all(), "Non-finite values in video_noise"

        an = f.get_tensor("audio_noise")
        assert an.dtype == torch.float32 and an.ndim == 4 and an.shape[:3] == (1, 32, 2) and an.shape[3] > 0, (
            f"audio_noise mismatch: {an.dtype} {tuple(an.shape)}"
        )
        assert torch.isfinite(an).all(), "Non-finite values in audio_noise"

        if denoise < 0.9999:
            assert "video_init" in keys, "video_init required when denoise < 1.0"
            vi = f.get_tensor("video_init")
            assert vi.dtype == torch.float32 and vi.shape == vn.shape
            assert torch.isfinite(vi).all(), "Non-finite values in video_init"
        else:
            assert "video_init" not in keys, "video_init must be omitted when denoise == 1.0"

        if denoise < 0.9999 or lock_audio:
            assert "audio_init" in keys, "audio_init required when denoise < 1.0 or lock_audio=1"
            ai = f.get_tensor("audio_init")
            assert ai.dtype == torch.float32 and ai.shape == an.shape
            assert torch.isfinite(ai).all(), "Non-finite values in audio_init"
        else:
            assert "audio_init" not in keys, "audio_init must be omitted when denoise == 1.0 and lock_audio=0"

        for k in range(num_cond):
            ck = f"cond_video_{k}"
            assert ck in keys, f"Missing {ck} declared by num_cond_videos={num_cond}"
            cv = f.get_tensor(ck)
            assert cv.dtype == torch.float32 and cv.ndim == 5 and cv.shape[0] == 1 and cv.shape[1] == 24
            assert torch.isfinite(cv).all(), f"Non-finite values in {ck}"

        pos = f.get_tensor("position_ids")
        assert pos.dtype == torch.float64 and pos.ndim == 2 and pos.shape[1] == 3 and pos.shape[0] > 0
        assert torch.isfinite(pos).all(), "Non-finite values in position_ids"

        segs = f.get_tensor("segments")
        assert segs.dtype == torch.int32 and segs.ndim == 2 and segs.shape[1] == 4 and segs.shape[0] >= 3
        assert int(segs[0, 0].item()) == 0, "First segment must start at 0"
        assert int(segs[-1, 1].item()) == pos.shape[0], (
            f"Last segment stop {int(segs[-1, 1].item())} != S={pos.shape[0]}"
        )
        for r in range(segs.shape[0]):
            s0, s1, kc, sub = [int(x) for x in segs[r].tolist()]
            assert 0 <= s0 <= s1 <= pos.shape[0]
            assert 0 <= kc <= 4 and sub >= 0
            if r > 0:
                assert s0 == int(segs[r - 1, 1].item()), "Segments must be contiguous"

        sigs = f.get_tensor("sigmas")
        assert sigs.dtype == torch.float32 and sigs.shape == (steps + 1,)
        assert torch.isfinite(sigs).all() and abs(float(sigs[-1].item())) < 1e-7

    return md


def _free_gpu_memory(comfy_mm=None) -> None:
    if comfy_mm is not None:
        comfy_mm.unload_all_models()
        comfy_mm.soft_empty_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_upscaler_3d_module():
    """Load LBH minimax_h3_latent_upscaler_3d package cleanly under ComfyUI context."""
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)
    pkg_dir = Path(UPSCALE_NODE_DIR) / "nodes"
    spec = importlib.util.spec_from_file_location(
        "minimax_h3_upscaler_pkg",
        str(pkg_dir / "__init__.py"),
        submodule_search_locations=[str(pkg_dir)],
    )
    if spec is None or spec.loader is None:
        # Fallback: create synthetic package namespace for relative imports
        import types

        pkg = types.ModuleType("_h3_upscale_nodes")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["_h3_upscale_nodes"] = pkg
        s_lat = importlib.util.spec_from_file_location(
            "_h3_upscale_nodes.h3_patch_lattice", str(pkg_dir / "h3_patch_lattice.py")
        )
        m_lat = importlib.util.module_from_spec(s_lat)
        sys.modules["_h3_upscale_nodes.h3_patch_lattice"] = m_lat
        s_lat.loader.exec_module(m_lat)

        s_lbh = importlib.util.spec_from_file_location(
            "_h3_upscale_nodes.minimax_h3_latent_upscaler_3d",
            str(pkg_dir / "minimax_h3_latent_upscaler_3d.py"),
        )
        m_lbh = importlib.util.module_from_spec(s_lbh)
        sys.modules["_h3_upscale_nodes.minimax_h3_latent_upscaler_3d"] = m_lbh
        s_lbh.loader.exec_module(m_lbh)
        return m_lbh

    import types

    pkg = types.ModuleType("_h3_upscale_nodes")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["_h3_upscale_nodes"] = pkg
    for mod_name in ("h3_patch_lattice", "minimax_h3_latent_upscaler_3d"):
        mspec = importlib.util.spec_from_file_location(
            f"_h3_upscale_nodes.{mod_name}", str(pkg_dir / f"{mod_name}.py")
        )
        mod = importlib.util.module_from_spec(mspec)
        sys.modules[f"_h3_upscale_nodes.{mod_name}"] = mod
        mspec.loader.exec_module(mod)
    return sys.modules["_h3_upscale_nodes.minimax_h3_latent_upscaler_3d"]


def run_dry_run(args: argparse.Namespace) -> None:
    """Pure-CPU verification of assets, prompt parsing, layout math, and §2.1 schema."""
    prompt_text, pic_refs = parse_and_verify_prompt(args.prompt_file, len(args.ref_images))
    ref_dims = [inspect_image_size(Path(p)) for p in args.ref_images]
    for required_ckpt in (args.qwen_model, args.video_vae, args.upscaler_model):
        if not Path(required_ckpt).is_file():
            raise FileNotFoundError(f"Required model file missing on disk: {required_ckpt}")

    # Small synthetic dimensions on CPU to keep dry-run fast (<0.5s) and tiny (<2 MB)
    stage = args.stage
    gen_cpu = torch.Generator(device="cpu").manual_seed(args.seed)
    l_txt = 64
    orig_t = 5
    orig_h = 8 if stage == "544p" else 16
    orig_w = 12 if stage == "544p" else 24
    aud_t = 16

    steps = args.steps
    denoise = args.denoise
    lock_audio = bool(args.lock_audio)

    text_embeds = torch.randn((l_txt, 5120), generator=gen_cpu, dtype=torch.float32).to(torch.bfloat16)
    text_token_tags = torch.zeros((l_txt,), dtype=torch.int32)
    video_noise, audio_noise = prepare_av_noise(
        (1, 24, orig_t, orig_h, orig_w),
        (1, 32, 2, aud_t),
        seed=args.seed,
        lock_audio=lock_audio,
    )

    cond_videos: List[torch.Tensor] = []
    for idx, (iw, ih) in enumerate(ref_dims):
        tw, th = compute_match_ref_size(iw, ih, args.width, args.height)
        # Scaled down 4x for synthetic CPU dry-run while preserving evenness
        hc = max(2, (th // 16 // 4) * 2)
        wc = max(2, (tw // 16 // 4) * 2)
        cond_videos.append(torch.randn((1, 24, 1, hc, wc), generator=gen_cpu, dtype=torch.float32))

    position_ids, segments = build_h3_packed_layout(
        text_len=l_txt,
        latent_t=orig_t,
        latent_h=orig_h,
        latent_w=orig_w,
        audio_t=aud_t,
        cond_video_shapes=[cv.shape for cv in cond_videos],
    )
    sigmas = build_simple_sigmas(steps=steps, denoise=denoise, shift_v=args.shift_v)

    tensors: Dict[str, torch.Tensor] = {
        "text_embeds": text_embeds,
        "text_token_tags": text_token_tags,
        "video_noise": video_noise,
        "audio_noise": audio_noise,
        "position_ids": position_ids,
        "segments": segments,
        "sigmas": sigmas,
    }
    if denoise < 0.9999:
        tensors["video_init"] = torch.randn_like(video_noise)
    if denoise < 0.9999 or lock_audio:
        tensors["audio_init"] = torch.randn_like(audio_noise)
    for idx, cv in enumerate(cond_videos):
        tensors[f"cond_video_{idx}"] = cv

    metadata = {
        "seed": str(args.seed),
        "steps": str(steps),
        "denoise": f"{denoise:.4f}",
        "shift_v": f"{args.shift_v:.4f}",
        "shift_a": f"{args.shift_a:.4f}",
        "dense_steps": str(args.dense_steps),
        "spark_topk": f"{args.spark_topk:.4f}",
        "lock_audio": "1" if lock_audio else "0",
        "num_cond_videos": str(len(cond_videos)),
        "orig_t": str(orig_t),
        "orig_h": str(orig_h),
        "orig_w": str(orig_w),
        "stage": stage,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out), metadata=metadata)
    md_read = validate_cond_safetensors(args.out, expected_stage=stage)

    # Also compute authentic target sequence geometry on CPU for sanity print
    frame_count, real_t, real_aud_t = temporal_shape(args.length)
    real_h = (args.height // 16) * (2 if stage == "1088p" else 1)
    real_w = (args.width // 16) * (2 if stage == "1088p" else 1)
    print(
        f"[DRY-RUN OK] stage={stage} out={args.out} "
        f"prompt_chars={len(prompt_text)} pic_tags={pic_refs} "
        f"real_target_latent=[1,24,{real_t},{real_h},{real_w}] audio=[1,32,2,{real_aud_t}] "
        f"sigmas={ [round(float(x), 5) for x in sigmas.tolist()] } "
        f"verified_keys={len(tensors)} verified_meta={len(md_read)} (CPU-only)"
    )


@torch.inference_mode()
def export_real_cond(args: argparse.Namespace) -> None:
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)

    import comfy.model_management as comfy_mm
    import comfy.sd
    import comfy.utils

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("GPU device requested for real conditioning export, but torch.cuda.is_available() is False")

    prompt_text, _ = parse_and_verify_prompt(args.prompt_file, len(args.ref_images))
    frame_count, latent_t, audio_t = temporal_shape(args.length)

    # Reuse text_embeds & cond_video_* from Stage-1 cond package if supplied in 1088p mode
    text_embeds: Optional[torch.Tensor] = None
    text_token_tags: Optional[torch.Tensor] = None
    cond_videos: List[torch.Tensor] = []

    if args.stage == "1088p" and args.stage1_cond is not None and args.stage1_cond.is_file():
        print(f"[1088p] Reusing text_embeds & cond_video_* from {args.stage1_cond}", flush=True)
        with safe_open(str(args.stage1_cond), framework="pt", device="cpu") as f:
            text_embeds = f.get_tensor("text_embeds").to(torch.bfloat16).contiguous()
            if "text_token_tags" in f.keys():
                text_token_tags = f.get_tensor("text_token_tags").to(torch.int32).contiguous()
            num_c = int((f.metadata() or {}).get("num_cond_videos", "0"))
            for k in range(num_c):
                cond_videos.append(f.get_tensor(f"cond_video_{k}").to(torch.float32).contiguous())

    if text_embeds is None:
        # Preprocess reference images identically to MiniMaxH3ReferenceToVideo(width=960, height=544, ref_image_size='match')
        resized_refs: List[torch.Tensor] = []
        for p in args.ref_images:
            img = load_pil_rgb_tensor(Path(p))
            ih, iw = int(img.shape[1]), int(img.shape[2])
            tw, th = compute_match_ref_size(iw, ih, args.width, args.height)
            samples = img[..., :3].movedim(-1, 1)
            resized = comfy.utils.common_upscale(samples, tw, th, "lanczos", "disabled").movedim(1, -1).contiguous()
            resized_refs.append(resized)

        # Step 1: Qwen3-VL text+vision encoding -> offload immediately
        print(f"[1/3] Encoding prompt + {len(resized_refs)} refs with Qwen3-VL: {args.qwen_model}", flush=True)
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(args.qwen_model)],
            clip_type=comfy.sd.CLIPType.MINIMAX,
        )
        ref_items = [{"type": "image", "data": r} for r in resized_refs]
        tokens = clip.tokenize(prompt_text, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        raw_te = cond[0][0]
        if raw_te.ndim == 3 and raw_te.shape[0] == 1:
            raw_te = raw_te[0]
        text_embeds = raw_te.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        cond_meta = cond[0][1] if len(cond[0]) > 1 and isinstance(cond[0][1], dict) else {}
        if "minimax_token_tags" in cond_meta and cond_meta["minimax_token_tags"] is not None:
            tags_t = cond_meta["minimax_token_tags"]
            if tags_t.ndim == 2 and tags_t.shape[0] == 1:
                tags_t = tags_t[0]
            text_token_tags = tags_t.detach().to(device="cpu", dtype=torch.int32).contiguous()

        del clip, tokens, cond, raw_te
        _free_gpu_memory(comfy_mm)

        # Step 2: Video VAE encode reference images -> offload immediately
        print(f"[2/3] Encoding {len(resized_refs)} reference images with Video VAE: {args.video_vae}", flush=True)
        vae_sd, vae_meta = comfy.utils.load_torch_file(str(args.video_vae), return_metadata=True)
        vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)
        for r in resized_refs:
            z = vae.encode(r).detach().to(device="cpu", dtype=torch.float32).contiguous()
            if z.ndim == 4:
                z = z.unsqueeze(2)
            cond_videos.append(z)
        del vae, vae_sd, vae_meta, resized_refs
        _free_gpu_memory(comfy_mm)

    video_init: Optional[torch.Tensor] = None
    audio_init: Optional[torch.Tensor] = None

    if args.stage == "544p":
        orig_h = args.height // 16
        orig_w = args.width // 16
        orig_t = latent_t
        target_audio_t = audio_t
        if args.denoise < 0.9999:
            video_init = torch.zeros((1, 24, orig_t, orig_h, orig_w), dtype=torch.float32)
        if args.denoise < 0.9999 or bool(args.lock_audio):
            audio_init = torch.zeros((1, 32, 2, target_audio_t), dtype=torch.float32)
    else:
        # Stage 2: 1088p 2x 3D Latent Upscaler
        if args.stage1_latent is None or not args.stage1_latent.is_file():
            raise FileNotFoundError(
                f"--stage 1088p requires an existing --stage1-latent file, got: {args.stage1_latent}"
            )
        print(f"[3/3] Upscaling Stage-1 latent {args.stage1_latent} via 3D Upscaler", flush=True)
        with safe_open(str(args.stage1_latent), framework="pt", device="cpu") as f:
            s1_keys = set(f.keys())
            v_key = "video_latent" if "video_latent" in s1_keys else "video"
            a_key = "audio_latent" if "audio_latent" in s1_keys else "audio"
            s1_video = f.get_tensor(v_key).to(torch.float32).contiguous()
            s1_audio = f.get_tensor(a_key).to(torch.float32).contiguous()

        lbh = _load_upscaler_3d_module()
        upscaler_name = Path(args.upscaler_model).name
        mode_cfg = {
            "mode": lbh.UpscaleMode("scale by multiplier"),
            "scale": 2.0,
            "width": args.width * 2,
            "height": args.height * 2,
            "megapixels": 1.0,
        }
        dev_arg = "cuda" if args.device.startswith("cuda") else "cpu"
        res = lbh.MinimaxH3LatentUpscaler3D.execute(
            {"samples": s1_video},
            upscaler_name,
            mode_cfg,
            32,     # align=32
            True,   # keep_proportion=True
            dev_arg,
            "fp16", # matches bench_r9700_vs_4060.py precision='fp16'
            True,   # offload_after_upscale=True
        )
        out_dict = res.args[0] if hasattr(res, "args") else res[0]
        video_init = out_dict["samples"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        audio_init = s1_audio.detach().to(device="cpu", dtype=torch.float32).contiguous()
        lbh.MODEL_CACHE.clear()
        del res, out_dict, s1_video, s1_audio
        _free_gpu_memory(comfy_mm)

        orig_t = int(video_init.shape[2])
        orig_h = int(video_init.shape[3])
        orig_w = int(video_init.shape[4])
        target_audio_t = int(audio_init.shape[3])

    lock_audio = bool(args.lock_audio)
    video_noise, audio_noise = prepare_av_noise(
        (1, 24, orig_t, orig_h, orig_w),
        (1, 32, 2, target_audio_t),
        seed=args.seed,
        lock_audio=lock_audio,
    )
    position_ids, segments = build_h3_packed_layout(
        text_len=int(text_embeds.shape[0]),
        latent_t=orig_t,
        latent_h=orig_h,
        latent_w=orig_w,
        audio_t=target_audio_t,
        cond_video_shapes=[cv.shape for cv in cond_videos],
    )
    sigmas = build_simple_sigmas(steps=args.steps, denoise=args.denoise, shift_v=args.shift_v)

    tensors: Dict[str, torch.Tensor] = {
        "text_embeds": text_embeds,
        "video_noise": video_noise,
        "audio_noise": audio_noise,
        "position_ids": position_ids,
        "segments": segments,
        "sigmas": sigmas,
    }
    if text_token_tags is not None:
        tensors["text_token_tags"] = text_token_tags
    if video_init is not None and args.denoise < 0.9999:
        tensors["video_init"] = video_init
    if audio_init is not None and (args.denoise < 0.9999 or lock_audio):
        tensors["audio_init"] = audio_init
    for idx, cv in enumerate(cond_videos):
        tensors[f"cond_video_{idx}"] = cv

    metadata = {
        "seed": str(args.seed),
        "steps": str(args.steps),
        "denoise": f"{args.denoise:.4f}",
        "shift_v": f"{args.shift_v:.4f}",
        "shift_a": f"{args.shift_a:.4f}",
        "dense_steps": str(args.dense_steps),
        "spark_topk": f"{args.spark_topk:.4f}",
        "lock_audio": "1" if lock_audio else "0",
        "num_cond_videos": str(len(cond_videos)),
        "orig_t": str(orig_t),
        "orig_h": str(orig_h),
        "orig_w": str(orig_w),
        "stage": args.stage,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out), metadata=metadata)
    validate_cond_safetensors(args.out, expected_stage=args.stage)
    print(
        f"[OK] Exported {args.stage} cond_in to {args.out} "
        f"(S={position_ids.shape[0]}, video=[1,24,{orig_t},{orig_h},{orig_w}], "
        f"audio=[1,32,2,{target_audio_t}], steps={args.steps}, denoise={args.denoise}, "
        f"size={args.out.stat().st_size / (1024 * 1024):.2f} MiB)",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MiniMax-H3 ComfyUI conditioning package")
    parser.add_argument("--stage", choices=["544p", "1088p"], default="544p")
    parser.add_argument("--out", type=Path, default=None, help="Output cond_in.safetensors path")
    parser.add_argument("--prompt-file", type=Path, default=Path(DEFAULT_PROMPT_FILE))
    parser.add_argument("--ref-images", type=Path, nargs="+", default=[Path(p) for p in DEFAULT_REF_IMAGES])
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--width", type=int, default=960, help="Stage-1 base pixel width (default 960)")
    parser.add_argument("--height", type=int, default=544, help="Stage-1 base pixel height (default 544)")
    parser.add_argument("--length", type=int, default=124, help="Clip length in frames at 24fps (default 124)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--denoise", type=float, default=None)
    parser.add_argument("--dense-steps", type=int, default=None)
    parser.add_argument("--spark-topk", type=float, default=0.20)
    parser.add_argument("--shift-v", type=float, default=12.0)
    parser.add_argument("--shift-a", type=float, default=3.0)
    parser.add_argument("--lock-audio", type=int, choices=[0, 1], default=None)
    parser.add_argument(
        "--stage1-latent",
        type=Path,
        default=None,
        help="Stage-1 output latent .safetensors (required for --stage 1088p unless --dry-run)",
    )
    parser.add_argument(
        "--stage1-cond",
        type=Path,
        default=None,
        help="Optional Stage-1 cond_544p.safetensors to reuse text_embeds & cond_video_* in 1088p mode",
    )
    parser.add_argument("--qwen-model", type=Path, default=Path(DEFAULT_QWEN_MODEL))
    parser.add_argument("--video-vae", type=Path, default=Path(DEFAULT_VIDEO_VAE))
    parser.add_argument("--upscaler-model", type=Path, default=Path(DEFAULT_UPSCALER_MODEL))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only validation & synthetic schema export")

    args = parser.parse_args()
    if args.stage == "544p":
        if args.steps is None:
            args.steps = 20
        if args.denoise is None:
            args.denoise = 1.0
        if args.dense_steps is None:
            args.dense_steps = 4
        if args.lock_audio is None:
            args.lock_audio = 0
        if args.out is None:
            args.out = (Path(__file__).resolve().parent.parent / f"build/cond_544p_s{args.seed}.safetensors")
    else:
        if args.steps is None:
            args.steps = 4
        if args.denoise is None:
            args.denoise = 0.50
        if args.dense_steps is None:
            args.dense_steps = 1
        if args.lock_audio is None:
            args.lock_audio = 1
        if args.out is None:
            args.out = (Path(__file__).resolve().parent.parent / f"build/cond_1088p_s{args.seed}.safetensors")
        if args.stage1_cond is None:
            cand = (Path(__file__).resolve().parent.parent / f"build/cond_544p_s{args.seed}.safetensors")
            if cand.is_file():
                args.stage1_cond = cand
    return args


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_run(args)
        return
    export_real_cond(args)


if __name__ == "__main__":
    main()
