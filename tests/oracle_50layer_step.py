#!/usr/bin/env python3
"""Generate Phase 1 (P1-C) 50-layer MiniMax-H3 single-step reference Oracle at S=1024.

Executes the authentic ComfyUI/PyTorch MiniMax-H3 forward components:
  TimeEmbedder -> TokenRefiner (condition_proj + 2x RefinerBlock + final_norm)
  -> Patchify/Pack & Embed -> 50x DiTBlock (both Dense and Spark 20% branches)
  -> FinalLayer (-out velocity convention)

Outputs:
  build/oracle_50layer_s1024.safetensors (by default)

Supports --dry-run on pure CPU (zero GPU access) to validate schema, keys, shapes,
dtypes, and safetensors serialization.
"""

from __future__ import annotations

import os
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_MODEL_PATH = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors")
DEFAULT_OUT_PATH = str(Path(__file__).resolve().parent.parent / "build/oracle_50layer_s1024.safetensors")
COMFY_ROOT = os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI"))

# Segment kind codes per PARALLEL_PLAN.md §2.1:
# 0=text, 1=ref_img/cond_video, 2=ref_audio, 3=audio, 4=video
KIND_TEXT = 0
KIND_COND_VIDEO = 1
KIND_REF_AUDIO = 2
KIND_AUDIO = 3
KIND_VIDEO = 4

# AdaLN modality tags per ComfyUI comfy/ldm/minimax/model.py:
# visual=0, text=1, audio=2
MOD_TAG_VISUAL = 0
MOD_TAG_TEXT = 1
MOD_TAG_AUDIO = 2

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(bf).clamp_min(1e-30))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def patchify_video(latent: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw).contiguous()


def unpatchify_video(
    rows: torch.Tensor,
    t: int,
    h: int,
    w: int,
    c: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw).contiguous()


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [B=1, C=32, ch=2, T] -> [2*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    _, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c).contiguous()


def unpack_audio(rows: torch.Tensor, ch: int = 2) -> torch.Tensor:
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0).contiguous()


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(latent_h: int, latent_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    area = math.sqrt(latent_h * latent_w)
    w_axis = _axis_from_sqrt_area(latent_w, 2, area)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(latent_h, 2, area), w_axis, indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), w_axis


def _video_t_grid(vt: int, origin: float) -> torch.Tensor:
    spans = torch.tensor([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(vt)], dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_packed_layout_s1024(
    l_txt: int = 192,
    vid_t: int = 3,
    vid_h: int = 24,
    vid_w: int = 32,
    aud_t: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact ComfyUI PackedLayout position_ids [S, 3] (F64) and segments [n_seg, 4] (I32).

    With defaults: 192 (text) + 256 (audio, 2*128) + 576 (video, 3*12*16) = 1024 tokens.
    """
    frame, w_grid = _frame_grid(vid_h, vid_w)
    n_audio = aud_t * 2
    n_video = vid_t * frame.shape[0]
    s_total = l_txt + n_audio + n_video

    # Text positions: [0..l_txt-1, 0, 0]
    pos_txt = torch.zeros((l_txt, 3), dtype=torch.float64)
    pos_txt[:, 0] = torch.arange(l_txt, dtype=torch.float64)

    cursor = float(l_txt)
    # Audio positions: channel-major, w pinned to w_grid[0] and w_grid[-1]
    pos_aud = torch.zeros((n_audio, 3), dtype=torch.float64)
    pos_aud[:, 0] = (cursor + torch.arange(aud_t, dtype=torch.float64)).repeat(2)
    pos_aud[:aud_t, 2] = float(w_grid[0])
    pos_aud[aud_t:, 2] = float(w_grid[-1])

    # Video positions: _video_grid(vid_t, frame, cursor)
    pos_vid = torch.empty((vid_t, frame.shape[0], 3), dtype=torch.float64)
    pos_vid[:, :, 0] = _video_t_grid(vid_t, cursor)[:, None]
    pos_vid[:, :, 1:] = frame[None]
    pos_vid = pos_vid.reshape(n_video, 3)

    position_ids = torch.cat([pos_txt, pos_aud, pos_vid], dim=0).contiguous()
    assert position_ids.shape == (s_total, 3)

    segments = torch.tensor(
        [
            [0, l_txt, KIND_TEXT, 0],
            [l_txt, l_txt + n_audio, KIND_AUDIO, 0],
            [l_txt + n_audio, s_total, KIND_VIDEO, 0],
        ],
        dtype=torch.int32,
    )
    return position_ids, segments


def compute_time_embedding(
    t_vals: torch.Tensor,
    proj_in_w: torch.Tensor,
    proj_in_b: torch.Tensor,
    proj_out_w: torch.Tensor,
    proj_out_b: torch.Tensor,
) -> torch.Tensor:
    """Exact ComfyUI TimeEmbedder(t) -> BF16 [M, 2688]."""
    freq_dim = proj_in_w.shape[1]
    half = freq_dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t_vals.device) / half
    )
    args = t_vals.to(torch.float32)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    h = F.silu(F.linear(emb, proj_in_w, proj_in_b))
    out_f32 = F.linear(h, proj_out_w, proj_out_b)
    return out_f32.to(torch.bfloat16).contiguous()


def run_token_refiner(
    text_embeds: torch.Tensor,
    st_file,
    device: torch.device,
    heads: int = 56,
    head_dim: int = 128,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact ComfyUI condition_proj + 2-layer BF16 TokenRefiner."""
    hidden = heads * head_dim  # Note: inner = 7168, model hidden = 5376
    cond_w = st_file.get_tensor("condition_proj.weight").to(device=device, dtype=torch.bfloat16)
    cond_b = st_file.get_tensor("condition_proj.bias").to(device=device, dtype=torch.bfloat16)
    x = F.linear(text_embeds.to(device=device, dtype=torch.bfloat16), cond_w, cond_b)
    model_hidden = x.shape[-1]

    for layer_idx in range(2):
        pfx = f"token_refiner.blocks.{layer_idx}"
        norm1_w = st_file.get_tensor(f"{pfx}.norm1.weight").to(device=device, dtype=torch.bfloat16)
        qkv_w = st_file.get_tensor(f"{pfx}.attn.qkv_proj.weight").to(device=device, dtype=torch.bfloat16)
        q_norm_w = st_file.get_tensor(f"{pfx}.attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
        k_norm_w = st_file.get_tensor(f"{pfx}.attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)
        out_w = st_file.get_tensor(f"{pfx}.attn.out_proj.weight").to(device=device, dtype=torch.bfloat16)
        norm2_w = st_file.get_tensor(f"{pfx}.norm2.weight").to(device=device, dtype=torch.bfloat16)
        fc1_w = st_file.get_tensor(f"{pfx}.mlp.fc1.weight").to(device=device, dtype=torch.bfloat16)
        fc2_w = st_file.get_tensor(f"{pfx}.mlp.fc2.weight").to(device=device, dtype=torch.bfloat16)

        h1 = F.rms_norm(x, (model_hidden,), weight=norm1_w, eps=eps)
        l_seq = h1.shape[0]
        q, k, v = F.linear(h1, qkv_w).split(hidden, dim=-1)
        q = F.rms_norm(q.view(l_seq, heads, head_dim), (head_dim,), weight=q_norm_w, eps=eps)
        k = F.rms_norm(k.view(l_seq, heads, head_dim), (head_dim,), weight=k_norm_w, eps=eps)
        v = v.view(l_seq, heads, head_dim)

        attn_out = F.scaled_dot_product_attention(
            q.permute(1, 0, 2).unsqueeze(0),
            k.permute(1, 0, 2).unsqueeze(0),
            v.permute(1, 0, 2).unsqueeze(0),
        ).squeeze(0).permute(1, 0, 2).reshape(l_seq, hidden)
        x = x + F.linear(attn_out, out_w)

        h2 = F.rms_norm(x, (model_hidden,), weight=norm2_w, eps=eps)
        fc1_out = F.linear(h2, fc1_w)
        gate_half, up_half = fc1_out.float().chunk(2, dim=-1)
        swiglu = (F.silu(gate_half) * up_half).to(torch.bfloat16)
        x = x + F.linear(swiglu, fc2_w)

    final_norm_w = st_file.get_tensor("token_refiner.final_norm.weight").to(device=device, dtype=torch.bfloat16)
    return F.rms_norm(x, (model_hidden,), weight=final_norm_w, eps=eps).contiguous()


def run_final_layer(
    h: torch.Tensor,
    t_emb: torch.Tensor,
    video_seg: tuple[int, int, int],
    audio_seg: tuple[int, int, int],
    st_file,
    device: torch.device,
    vid_t: int,
    vid_h: int,
    vid_w: int,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ComfyUI FinalLayer + unpatchify/unpack + (-out) velocity convention."""
    hidden = h.shape[-1]
    norm_w = st_file.get_tensor("final_layer.norm.weight").to(device=device, dtype=torch.bfloat16)
    adaln_w = st_file.get_tensor("final_layer.adaln_proj.linear.weight").to(device=device, dtype=torch.bfloat16)
    adaln_b = st_file.get_tensor("final_layer.adaln_proj.linear.bias").to(device=device, dtype=torch.bfloat16)
    v_out_w = st_file.get_tensor("final_layer.video_out.weight").to(device=device, dtype=torch.float32)
    v_out_b = st_file.get_tensor("final_layer.video_out.bias").to(device=device, dtype=torch.float32)
    a_out_w = st_file.get_tensor("final_layer.audio_out.weight").to(device=device, dtype=torch.float32)
    a_out_b = st_file.get_tensor("final_layer.audio_out.bias").to(device=device, dtype=torch.float32)

    adaln_out = F.linear(F.silu(t_emb), adaln_w, adaln_b)
    shift, scale = adaln_out.chunk(2, dim=-1)  # [M, hidden] each

    va, vb, v_t_idx = video_seg
    v_mod = (F.rms_norm(h[va:vb], (hidden,), weight=norm_w, eps=eps) * (1.0 + scale[v_t_idx]) + shift[v_t_idx]).float()
    v_rows = F.linear(v_mod, v_out_w, v_out_b)
    video_vel = -unpatchify_video(v_rows, vid_t, vid_h // 2, vid_w // 2, c=24, patch_size=(1, 2, 2))

    aa, ab, a_t_idx = audio_seg
    a_mod = (F.rms_norm(h[aa:ab], (hidden,), weight=norm_w, eps=eps) * (1.0 + scale[a_t_idx]) + shift[a_t_idx]).float()
    a_rows = F.linear(a_mod, a_out_w, a_out_b)
    audio_vel = -unpack_audio(a_rows, ch=2)

    return video_vel.to(torch.float32).contiguous(), audio_vel.to(torch.float32).contiguous()


REQUIRED_TENSOR_SPECS = {
    "text_embeds": torch.bfloat16,
    "x_video": torch.float32,
    "x_audio": torch.float32,
    "position_ids": torch.float64,
    "segments": torch.int32,
    "mod_segments": torch.int32,
    "unique_t": torch.float32,
    "t_v": torch.float32,
    "t_a": torch.float32,
    "t_emb": torch.bfloat16,
    "h_after_refiner": torch.bfloat16,
    "h_packed_in": torch.bfloat16,
    "h_after_b0": torch.bfloat16,
    "h_after_b24": torch.bfloat16,
    "h_after_b49": torch.bfloat16,
    "h_after_b0_spark": torch.bfloat16,
    "h_after_b24_spark": torch.bfloat16,
    "y_dense_ref": torch.bfloat16,
    "y_spark_ref": torch.bfloat16,
    "out_video_dense": torch.float32,
    "out_audio_dense": torch.float32,
    "out_video_spark": torch.float32,
    "out_audio_spark": torch.float32,
}


def validate_oracle_file(path: Path, expected_s: int, expected_hidden: int) -> None:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        missing = set(REQUIRED_TENSOR_SPECS.keys()) - keys
        if missing:
            raise AssertionError(f"Missing required oracle keys: {sorted(missing)}")
        for name, expected_dtype in REQUIRED_TENSOR_SPECS.items():
            t = f.get_tensor(name)
            if t.dtype != expected_dtype:
                raise AssertionError(f"Key {name}: expected dtype {expected_dtype}, got {t.dtype}")
            if t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                if not bool(torch.isfinite(t).all()):
                    raise AssertionError(f"Key {name} contains NaN/Inf")
        assert f.get_tensor("position_ids").shape == (expected_s, 3)
        assert f.get_tensor("segments").ndim == 2 and f.get_tensor("segments").shape[1] == 4
        assert f.get_tensor("y_dense_ref").shape == (expected_s, expected_hidden)
        assert f.get_tensor("y_spark_ref").shape == (expected_s, expected_hidden)
        assert "sigma_v" in meta and "t_v" in meta and "t_a" in meta and "seq_len" in meta


@torch.no_grad()
def run_dry_run(out_path: Path) -> None:
    """Pure-CPU synthetic check (zero GPU touch) verifying all keys, shapes, dtypes, and I/O."""
    l_txt, vid_t, vid_h, vid_w, aud_t = 16, 1, 4, 4, 8
    hidden = 128
    text_dim = 64
    t_dim = 64
    position_ids, segments = build_packed_layout_s1024(
        l_txt=l_txt, vid_t=vid_t, vid_h=vid_h, vid_w=vid_w, aud_t=aud_t
    )
    s_total = int(position_ids.shape[0])  # 16 + 16 + 4 = 36

    sigma_v = 0.75
    shift_v, shift_a = 12.0, 3.0
    sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
    t_v_val = 1.0 - sigma_v
    t_a_val = 1.0 - sigma_a
    unique_t_list = sorted({t_v_val, t_a_val})
    t_row = {t: i for i, t in enumerate(unique_t_list)}

    mod_segments = torch.tensor(
        [
            [0, l_txt, t_row[t_v_val] * 3 + MOD_TAG_TEXT],
            [l_txt, l_txt + aud_t * 2, t_row[t_a_val] * 3 + MOD_TAG_AUDIO],
            [l_txt + aud_t * 2, s_total, t_row[t_v_val] * 3 + MOD_TAG_VISUAL],
        ],
        dtype=torch.int32,
    )

    gen = torch.Generator(device="cpu").manual_seed(20261215)
    text_embeds = torch.randn((l_txt, text_dim), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    x_video = torch.randn((1, 24, vid_t, vid_h, vid_w), generator=gen, dtype=torch.float32)
    x_audio = torch.randn((1, 32, 2, aud_t), generator=gen, dtype=torch.float32)
    t_emb = torch.randn((len(unique_t_list), t_dim), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    h_ref = torch.randn((l_txt, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    h_pack = torch.randn((s_total, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    h_b0 = (h_pack.float() * 1.01).to(torch.bfloat16)
    h_b24 = (h_pack.float() * 1.02).to(torch.bfloat16)
    h_b49 = (h_pack.float() * 1.03).to(torch.bfloat16)
    h_spark = (h_pack.float() * 1.028).to(torch.bfloat16)

    tensors = {
        "text_embeds": text_embeds,
        "x_video": x_video,
        "x_audio": x_audio,
        "position_ids": position_ids,
        "segments": segments,
        "mod_segments": mod_segments,
        "unique_t": torch.tensor(unique_t_list, dtype=torch.float32),
        "t_v": torch.tensor([t_v_val], dtype=torch.float32),
        "t_a": torch.tensor([t_a_val], dtype=torch.float32),
        "t_emb": t_emb,
        "h_after_refiner": h_ref,
        "h_packed_in": h_pack,
        "h_after_b0": h_b0,
        "h_after_b24": h_b24,
        "h_after_b49": h_b49,
        "h_after_b0_spark": h_b0.clone(),
        "h_after_b24_spark": h_b24.clone(),
        "y_dense_ref": h_b49.clone(),
        "y_spark_ref": h_spark,
        "out_video_dense": torch.randn_like(x_video),
        "out_audio_dense": torch.randn_like(x_audio),
        "out_video_spark": torch.randn_like(x_video),
        "out_audio_spark": torch.randn_like(x_audio),
    }
    metadata = {
        "mode": "dry_run",
        "seq_len": str(s_total),
        "hidden_size": str(hidden),
        "num_layers": "50",
        "sigma_v": f"{sigma_v:.8f}",
        "sigma_a": f"{sigma_a:.8f}",
        "t_v": f"{t_v_val:.8f}",
        "t_a": f"{t_a_val:.8f}",
        "shift_v": f"{shift_v:.4f}",
        "shift_a": f"{shift_a:.4f}",
        "spark_topk": "0.20",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=metadata)
    validate_oracle_file(out_path, expected_s=s_total, expected_hidden=hidden)
    print(
        f"[DRY-RUN OK] Validated 50-layer Oracle schema at {out_path} "
        f"(S={s_total}, keys={len(tensors)}, size={out_path.stat().st_size} B, CPU-only)"
    )


@torch.no_grad()
def generate_real_50layer_oracle(model_path: Path, out_path: Path, device_str: str) -> None:
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)
    import comfy_kitchen as ck
    from comfy_kitchen.backends.hip import int8_linear as hip_int8_linear

    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested, but torch.cuda.is_available() is False")

    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    # Exact S=1024 PackedLayout: 192 text + 256 audio (2*128) + 576 video (3*12*16) = 1024
    l_txt, vid_t, vid_h, vid_w, aud_t = 192, 3, 24, 32, 128
    position_ids, segments = build_packed_layout_s1024(
        l_txt=l_txt, vid_t=vid_t, vid_h=vid_h, vid_w=vid_w, aud_t=aud_t
    )
    s_total = int(position_ids.shape[0])
    assert s_total == 1024

    heads = 56
    head_dim = 128
    inner = heads * head_dim
    hidden = 5376
    text_dim = 5120
    eps = 1e-5

    sigma_v = 0.75
    shift_v, shift_a = 12.0, 3.0
    sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
    t_v_val = 1.0 - sigma_v
    t_a_val = 1.0 - sigma_a
    unique_t_list = sorted({t_v_val, t_a_val})
    t_row = {t: i for i, t in enumerate(unique_t_list)}

    mod_segments_list = [
        (0, l_txt, t_row[t_v_val] * 3 + MOD_TAG_TEXT),
        (l_txt, l_txt + aud_t * 2, t_row[t_a_val] * 3 + MOD_TAG_AUDIO),
        (l_txt + aud_t * 2, s_total, t_row[t_v_val] * 3 + MOD_TAG_VISUAL),
    ]
    mod_segments = torch.tensor(mod_segments_list, dtype=torch.int32)

    gen = torch.Generator(device="cpu").manual_seed(20261215)
    text_embeds = (torch.randn((l_txt, text_dim), generator=gen, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    x_video = torch.randn((1, 24, vid_t, vid_h, vid_w), generator=gen, dtype=torch.float32)
    x_audio = torch.randn((1, 32, 2, aud_t), generator=gen, dtype=torch.float32)

    t0 = time.monotonic()
    print(f"[INFO] Opening {model_path} for S={s_total} 50-layer single-step Oracle on {device}...")

    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        # 1. TimeEmbedder
        te_in_w = f.get_tensor("time_embedder.proj_in.weight").to(device=device, dtype=torch.float32)
        te_in_b = f.get_tensor("time_embedder.proj_in.bias").to(device=device, dtype=torch.float32)
        te_out_w = f.get_tensor("time_embedder.proj_out.weight").to(device=device, dtype=torch.float32)
        te_out_b = f.get_tensor("time_embedder.proj_out.bias").to(device=device, dtype=torch.float32)
        unique_t = torch.tensor(unique_t_list, dtype=torch.float32, device=device)
        t_emb = compute_time_embedding(unique_t, te_in_w, te_in_b, te_out_w, te_out_b)
        del te_in_w, te_in_b, te_out_w, te_out_b

        # 2. TokenRefiner
        h_after_refiner = run_token_refiner(text_embeds, f, device=device, heads=heads, head_dim=head_dim, eps=eps)

        # 3. Patchify/Pack & Embed
        vp_w = f.get_tensor("video_patch_proj.weight").to(device=device, dtype=torch.float32)
        vp_b = f.get_tensor("video_patch_proj.bias").to(device=device, dtype=torch.float32)
        ap_w = f.get_tensor("audio_patch_proj.weight").to(device=device, dtype=torch.float32)
        ap_b = f.get_tensor("audio_patch_proj.bias").to(device=device, dtype=torch.float32)

        video_rows = patchify_video(x_video.to(device=device, dtype=torch.float32), (1, 2, 2))
        video_embed = F.linear(video_rows, vp_w, vp_b).to(torch.bfloat16)
        audio_rows = pack_audio(x_audio.to(device=device, dtype=torch.float32))
        audio_embed = F.linear(audio_rows, ap_w, ap_b).to(torch.bfloat16)
        del vp_w, vp_b, ap_w, ap_b, video_rows, audio_rows

        h_packed_in = torch.cat([h_after_refiner, audio_embed, video_embed], dim=0).contiguous()
        assert h_packed_in.shape == (s_total, hidden)

        # 4. RoPE rotation table
        inv_freq = f.get_tensor("rope.inv_freq").to(device=device, dtype=torch.float32)
        pos_f32 = position_ids.to(torch.float32).to(device)
        ang = (pos_f32.unsqueeze(-1) * inv_freq.view(1, 1, -1)).reshape(s_total, 48)
        c_ang, s_ang = torch.cos(ang), torch.sin(ang)
        rope_freqs_bf16 = (
            torch.stack([c_ang, -s_ang, s_ang, c_ang], dim=-1)
            .reshape(1, s_total, 1, 48, 2, 2)
            .to(torch.bfloat16)
            .contiguous()
        )

        # 5. Stream 50 DiTBlocks for both Dense and Spark(20%) branches
        h_dense = h_packed_in.clone()
        h_spark = h_packed_in.clone()
        t_silu = F.silu(t_emb)

        checkpoints: dict[str, torch.Tensor] = {}
        for i in range(50):
            pfx = f"blocks.{i}"
            norm1_w = f.get_tensor(f"{pfx}.norm1.weight").to(device=device, dtype=torch.bfloat16)
            norm2_w = f.get_tensor(f"{pfx}.norm2.weight").to(device=device, dtype=torch.bfloat16)
            q_norm_w = f.get_tensor(f"{pfx}.attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
            k_norm_w = f.get_tensor(f"{pfx}.attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)

            adaln_w = f.get_tensor(f"{pfx}.adaln_proj.linear.weight").to(device=device)
            adaln_s = f.get_tensor(f"{pfx}.adaln_proj.linear.weight_scale").to(device=device, dtype=torch.float32)
            adaln_b = f.get_tensor(f"{pfx}.adaln_proj.linear.bias").to(device=device, dtype=torch.bfloat16)
            qkv_w = f.get_tensor(f"{pfx}.attn.qkv_proj.weight").to(device=device)
            qkv_s = f.get_tensor(f"{pfx}.attn.qkv_proj.weight_scale").to(device=device, dtype=torch.float32)
            out_w = f.get_tensor(f"{pfx}.attn.out_proj.weight").to(device=device)
            out_s = f.get_tensor(f"{pfx}.attn.out_proj.weight_scale").to(device=device, dtype=torch.float32)
            fc1_w = f.get_tensor(f"{pfx}.mlp.fc1.weight").to(device=device)
            fc1_s = f.get_tensor(f"{pfx}.mlp.fc1.weight_scale").to(device=device, dtype=torch.float32)
            fc2_w = f.get_tensor(f"{pfx}.mlp.fc2.weight").to(device=device)
            fc2_s = f.get_tensor(f"{pfx}.mlp.fc2.weight_scale").to(device=device, dtype=torch.float32)

            adaln_raw = hip_int8_linear(
                t_silu, adaln_w, adaln_s, bias=adaln_b, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=64
            )
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                adaln_raw.view(len(unique_t_list) * 3, 6 * hidden).chunk(6, dim=-1)
            )

            def step_branch(x_cur: torch.Tensor, use_spark: bool) -> torch.Tensor:
                h1 = F.rms_norm(x_cur, (hidden,), weight=norm1_w, eps=eps)
                for a, b, r in mod_segments_list:
                    h1[a:b].mul_(1.0 + scale_msa[r]).add_(shift_msa[r])
                qkv = hip_int8_linear(
                    h1, qkv_w, qkv_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
                )
                q_raw, k_raw, v_raw = qkv.split(inner, dim=-1)
                v_3d = v_raw.view(s_total, heads, head_dim).contiguous()
                q_4d, k_4d = ck.rms_rope_split_half(
                    q_raw.view(1, s_total, heads, head_dim).contiguous(),
                    k_raw.view(1, s_total, heads, head_dim).contiguous(),
                    rope_freqs_bf16,
                    q_norm_w,
                    k_norm_w,
                    epsilon=eps,
                    rot_dim=96,
                )
                q_3d, k_3d = q_4d[0].contiguous(), k_4d[0].contiguous()
                if use_spark:
                    attn_out = ck.sol_attn(
                        q_3d.unsqueeze(0),
                        k_3d.unsqueeze(0),
                        v_3d.unsqueeze(0),
                        topk_ratio=0.2,
                        sink_blocks=[0, 0],
                        tail=True,
                    )[0].reshape(s_total, inner).contiguous()
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_3d.permute(1, 0, 2).unsqueeze(0),
                        k_3d.permute(1, 0, 2).unsqueeze(0),
                        v_3d.permute(1, 0, 2).unsqueeze(0),
                    ).squeeze(0).permute(1, 0, 2).reshape(s_total, inner).contiguous()

                attn_proj = hip_int8_linear(
                    attn_out, out_w, out_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
                )
                x_mid = x_cur.clone()
                for a, b, r in mod_segments_list:
                    x_mid[a:b].addcmul_(attn_proj[a:b], gate_msa[r])

                h2 = F.rms_norm(x_mid, (hidden,), weight=norm2_w, eps=eps)
                for a, b, r in mod_segments_list:
                    h2[a:b].mul_(1.0 + scale_mlp[r]).add_(shift_mlp[r])
                fc1_out = hip_int8_linear(
                    h2, fc1_w, fc1_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
                )
                mlp_out = hip_int8_linear(
                    fc1_out,
                    fc2_w,
                    fc2_s,
                    bias=None,
                    out_dtype=torch.bfloat16,
                    convrot=True,
                    convrot_groupsize=256,
                    input_act="swiglu",
                )
                x_next = x_mid.clone()
                for a, b, r in mod_segments_list:
                    x_next[a:b].addcmul_(mlp_out[a:b], gate_mlp[r])
                return x_next

            h_dense = step_branch(h_dense, use_spark=False)
            h_spark = step_branch(h_spark, use_spark=True)

            if i in (0, 24, 49):
                checkpoints[f"h_after_b{i}"] = h_dense.cpu()
                if i in (0, 24):
                    checkpoints[f"h_after_b{i}_spark"] = h_spark.cpu()
                print(
                    f"  [Layer {i:02d}/49] dense_norm={h_dense.float().norm().item():.1f} "
                    f"spark_cos={cos_sim(h_dense, h_spark):.6f} relL2={rel_l2(h_spark, h_dense):.5f}"
                )

            del (
                norm1_w, norm2_w, q_norm_w, k_norm_w,
                adaln_w, adaln_s, adaln_b, qkv_w, qkv_s, out_w, out_s, fc1_w, fc1_s, fc2_w, fc2_s,
                adaln_raw,
            )

        # 6. FinalLayer
        aud_seg = (l_txt, l_txt + aud_t * 2, t_row[t_a_val])
        vid_seg = (l_txt + aud_t * 2, s_total, t_row[t_v_val])
        out_video_dense, out_audio_dense = run_final_layer(
            h_dense, t_emb, vid_seg, aud_seg, f, device=device, vid_t=vid_t, vid_h=vid_h, vid_w=vid_w, eps=eps
        )
        out_video_spark, out_audio_spark = run_final_layer(
            h_spark, t_emb, vid_seg, aud_seg, f, device=device, vid_t=vid_t, vid_h=vid_h, vid_w=vid_w, eps=eps
        )

    tensors = {
        "text_embeds": text_embeds.cpu(),
        "x_video": x_video.cpu(),
        "x_audio": x_audio.cpu(),
        "position_ids": position_ids.cpu(),
        "segments": segments.cpu(),
        "mod_segments": mod_segments.cpu(),
        "unique_t": torch.tensor(unique_t_list, dtype=torch.float32),
        "t_v": torch.tensor([t_v_val], dtype=torch.float32),
        "t_a": torch.tensor([t_a_val], dtype=torch.float32),
        "t_emb": t_emb.cpu(),
        "h_after_refiner": h_after_refiner.cpu(),
        "h_packed_in": h_packed_in.cpu(),
        "h_after_b0": checkpoints["h_after_b0"],
        "h_after_b24": checkpoints["h_after_b24"],
        "h_after_b49": checkpoints["h_after_b49"],
        "h_after_b0_spark": checkpoints["h_after_b0_spark"],
        "h_after_b24_spark": checkpoints["h_after_b24_spark"],
        "y_dense_ref": h_dense.cpu(),
        "y_spark_ref": h_spark.cpu(),
        "out_video_dense": out_video_dense.cpu(),
        "out_audio_dense": out_audio_dense.cpu(),
        "out_video_spark": out_video_spark.cpu(),
        "out_audio_spark": out_audio_spark.cpu(),
    }
    metadata = {
        "mode": "real_50layer",
        "model_path": str(model_path),
        "seq_len": str(s_total),
        "hidden_size": str(hidden),
        "num_layers": "50",
        "l_txt": str(l_txt),
        "vid_t": str(vid_t),
        "vid_h": str(vid_h),
        "vid_w": str(vid_w),
        "aud_t": str(aud_t),
        "sigma_v": f"{sigma_v:.8f}",
        "sigma_a": f"{sigma_a:.8f}",
        "t_v": f"{t_v_val:.8f}",
        "t_a": f"{t_a_val:.8f}",
        "shift_v": f"{shift_v:.4f}",
        "shift_a": f"{shift_a:.4f}",
        "spark_topk": "0.20",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=metadata)
    validate_oracle_file(out_path, expected_s=s_total, expected_hidden=hidden)
    elapsed = time.monotonic() - t0
    print(
        f"[OK] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {elapsed:.1f}s | "
        f"Spark vs Dense y: cos={cos_sim(tensors['y_dense_ref'], tensors['y_spark_ref']):.6f}, "
        f"video_vel cos={cos_sim(tensors['out_video_dense'], tensors['out_video_spark']):.6f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export S=1024 50-layer MiniMax-H3 single-step Oracle")
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL_PATH), help="Path to H3 safetensors")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT_PATH), help="Output Oracle safetensors path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device for full 50-layer Oracle")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only synthetic schema/key/dtype self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_run(args.out)
        return
    generate_real_50layer_oracle(args.model, args.out, args.device)


if __name__ == "__main__":
    main()
