#!/usr/bin/env python3
"""Generate Phase 0 PyTorch/comfy_kitchen gold reference Oracles for blocks.0.

Outputs:
  - build/oracle_hadamard.safetensors
  - build/oracle_b0_s1024.safetensors       (legacy synthetic randn*0.5 t_emb for T1/T2/T3 compatibility)
  - build/oracle_b0_s1024_realt.safetensors (authentic H3 TimeEmbedder t=[0.85, 0.50, 0.0] for T4 full-block gate)
"""

import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import comfy_kitchen as ck
from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
from comfy_kitchen.backends.eager.sol_attn import sol_attn as eager_sol_attn
from comfy_kitchen.backends.hip import (
    dequantize_int8_convrot_weight_dtype,
    int8_linear as hip_int8_linear,
)

MODEL_PATH = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors")
BUILD_DIR = (Path(__file__).resolve().parent.parent / "build")


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(bf).clamp_min(1e-30))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def convrot_quant_fp32_ref(x_f32: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, k = x_f32.shape
    h = _build_hadamard(group_size, device=x_f32.device, dtype=torch.float32)
    x_rot = torch.matmul(x_f32.reshape(rows, k // group_size, group_size), h).reshape(rows, k)
    row_scale = (x_rot.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
    q = torch.clamp(torch.round(x_rot / row_scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return x_rot.contiguous(), q.contiguous(), row_scale.contiguous()


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    wf = weight.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * wf


def build_realistic_positions(s: int, device: torch.device) -> torch.Tensor:
    assert s == 1024
    pos = torch.zeros((s, 3), dtype=torch.float32, device=device)
    # Seg 0: [0, 150) text
    pos[0:150, 0] = torch.arange(150, dtype=torch.float32, device=device)
    # Seg 1: [150, 220) ref_audio (35 stereo frames = 70 tokens)
    pos[150:185, 0] = 150.0 + torch.arange(35, dtype=torch.float32, device=device)
    pos[150:185, 2] = -14.0
    pos[185:220, 0] = 150.0 + torch.arange(35, dtype=torch.float32, device=device)
    pos[185:220, 2] = 14.0
    # Seg 2: [220, 412) ref_img (12x16 = 192 patches at t=186)
    hh = torch.linspace(-12.0, 12.0, 12, device=device)
    ww = torch.linspace(-16.0, 16.0, 16, device=device)
    gh, gw = torch.meshgrid(hh, ww, indexing="ij")
    pos[220:412, 0] = 186.0
    pos[220:412, 1] = gh.reshape(-1)
    pos[220:412, 2] = gw.reshape(-1)
    # Seg 3: [412, 540) target audio (64 stereo frames = 128 tokens)
    pos[412:476, 0] = 188.0 + torch.arange(64, dtype=torch.float32, device=device)
    pos[412:476, 2] = -15.0
    pos[476:540, 0] = 188.0 + torch.arange(64, dtype=torch.float32, device=device)
    pos[476:540, 2] = 15.0
    # Seg 4: [540, 1024) target video (4 frames x 11x11 = 484 tokens)
    vh = torch.linspace(-14.0, 14.0, 11, device=device)
    vw = torch.linspace(-14.0, 14.0, 11, device=device)
    vgh, vgw = torch.meshgrid(vh, vw, indexing="ij")
    frame_hw = torch.stack([vgh.reshape(-1), vgw.reshape(-1)], dim=-1)
    for f in range(4):
        a = 540 + f * 121
        b = a + 121
        pos[a:b, 0] = 188.0 + f * (20.0 / 3.0)
        pos[a:b, 1:] = frame_hw
    return pos


@torch.no_grad()
def generate_hadamard_oracle(device: torch.device) -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    x64_bf16 = (torch.randn((16, 2688), generator=gen, dtype=torch.float32) * 0.8).to(torch.bfloat16).to(device)
    x256_bf16 = (torch.randn((16, 5376), generator=gen, dtype=torch.float32) * 0.8).to(torch.bfloat16).to(device)

    x64_f32 = x64_bf16.float()
    x256_f32 = x256_bf16.float()

    y64, q64, s64 = convrot_quant_fp32_ref(x64_f32, 64)
    _, q64_silu, s64_silu = convrot_quant_fp32_ref(F.silu(x64_f32), 64)
    y256, q256, s256 = convrot_quant_fp32_ref(x256_f32, 256)

    out_path = BUILD_DIR / "oracle_hadamard.safetensors"
    tensors = {
        "x_g64_f32": x64_f32.cpu(),
        "x_g64_bf16": x64_bf16.cpu(),
        "y_g64_f32": y64.cpu(),
        "q_g64": q64.cpu(),
        "scale_g64": s64.cpu(),
        "q_g64_silu": q64_silu.cpu(),
        "scale_g64_silu": s64_silu.cpu(),
        "x_g256_f32": x256_f32.cpu(),
        "x_g256_bf16": x256_bf16.cpu(),
        "y_g256_f32": y256.cpu(),
        "q_g256": q256.cpu(),
        "scale_g256": s256.cpu(),
    }
    save_file(tensors, str(out_path))
    print(f"[OK] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def compute_real_time_embed(
    t_vals: torch.Tensor,
    proj_in_w: torch.Tensor,
    proj_in_b: torch.Tensor,
    proj_out_w: torch.Tensor,
    proj_out_b: torch.Tensor,
) -> torch.Tensor:
    """Exact ComfyUI MiniMaxH3 TimeEmbedder.forward(t) -> BF16 [M, 2688]."""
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


@torch.no_grad()
def generate_block0_oracle(device: torch.device, use_real_time_embedder: bool = False) -> None:
    assert torch.cuda.is_available(), "GPU required for comfy_kitchen HIP Oracle"
    S = 1024
    M = 3
    H = 56
    D = 128
    HIDDEN = 5376
    INNER = H * D
    FFN = 14336
    EPS = 1e-5

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        inv_freq = f.get_tensor("rope.inv_freq").to(device=device, dtype=torch.float32)
        norm1_w = f.get_tensor("blocks.0.norm1.weight").to(device=device, dtype=torch.bfloat16)
        norm2_w = f.get_tensor("blocks.0.norm2.weight").to(device=device, dtype=torch.bfloat16)
        q_norm_w = f.get_tensor("blocks.0.attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
        k_norm_w = f.get_tensor("blocks.0.attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)

        adaln_w = f.get_tensor("blocks.0.adaln_proj.linear.weight").to(device=device)
        adaln_s = f.get_tensor("blocks.0.adaln_proj.linear.weight_scale").to(device=device, dtype=torch.float32)
        adaln_b = f.get_tensor("blocks.0.adaln_proj.linear.bias").to(device=device, dtype=torch.bfloat16)

        qkv_w = f.get_tensor("blocks.0.attn.qkv_proj.weight").to(device=device)
        qkv_s = f.get_tensor("blocks.0.attn.qkv_proj.weight_scale").to(device=device, dtype=torch.float32)

        out_w = f.get_tensor("blocks.0.attn.out_proj.weight").to(device=device)
        out_s = f.get_tensor("blocks.0.attn.out_proj.weight_scale").to(device=device, dtype=torch.float32)

        fc1_w = f.get_tensor("blocks.0.mlp.fc1.weight").to(device=device)
        fc1_s = f.get_tensor("blocks.0.mlp.fc1.weight_scale").to(device=device, dtype=torch.float32)

        fc2_w = f.get_tensor("blocks.0.mlp.fc2.weight").to(device=device)
        fc2_s = f.get_tensor("blocks.0.mlp.fc2.weight_scale").to(device=device, dtype=torch.float32)

        if use_real_time_embedder:
            te_in_w = f.get_tensor("time_embedder.proj_in.weight").to(device=device, dtype=torch.float32)
            te_in_b = f.get_tensor("time_embedder.proj_in.bias").to(device=device, dtype=torch.float32)
            te_out_w = f.get_tensor("time_embedder.proj_out.weight").to(device=device, dtype=torch.float32)
            te_out_b = f.get_tensor("time_embedder.proj_out.bias").to(device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(20261216)
    # Realistic structured multi-modal hidden states + non-flat variation across tokens
    token_slope = torch.linspace(0.5, 1.5, S, dtype=torch.float32).unsqueeze(-1)
    x_in = (torch.randn((S, HIDDEN), generator=gen, dtype=torch.float32) * token_slope).to(torch.bfloat16).to(device)
    if use_real_time_embedder:
        # Consume exact same RNG state draw if needed, then compute authentic H3 TimeEmbedder for t=[0.85, 0.50, 0.0]
        t_vals = torch.tensor([0.85, 0.50, 0.0], dtype=torch.float32, device=device)
        t_emb = compute_real_time_embed(t_vals, te_in_w, te_in_b, te_out_w, te_out_b)
        print(
            f"[INFO] Real TimeEmbedder t=[0.85, 0.50, 0.0]: t_emb std={t_emb.float().std().item():.6f}, "
            f"max_abs={t_emb.float().abs().max().item():.6f}"
        )
    else:
        t_emb = (torch.randn((M, 2688), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)

    # 5 ModSegments covering [0, 1024) across 3 timesteps and 3 modalities (0=visual, 1=text, 2=audio)
    mod_segments_list = [
        (0, 150, 1),     # t0 text
        (150, 220, 8),   # t2 ref_audio
        (220, 412, 6),   # t2 ref_img
        (412, 540, 5),   # t1 target audio
        (540, 1024, 0),  # t0 target video
    ]
    mod_segments = torch.tensor(mod_segments_list, dtype=torch.int32, device=device)

    pos = build_realistic_positions(S, device)
    ang = (pos.unsqueeze(-1) * inv_freq.view(1, 1, 16)).reshape(S, 48)
    cos_f32 = torch.cos(ang).contiguous()
    sin_f32 = torch.sin(ang).contiguous()
    rope_freqs_bf16 = torch.stack([cos_f32, -sin_f32, sin_f32, cos_f32], dim=-1).reshape(1, S, 1, 48, 2, 2).to(torch.bfloat16)

    # 1. AdaLN projection (matches AdalnProj.forward in comfy/ldm/minimax/model.py)
    t_silu = F.silu(t_emb)
    adaln_raw = hip_int8_linear(
        t_silu, adaln_w, adaln_s, bias=adaln_b, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=64
    )
    adaln_chunks = adaln_raw.view(M * 3, 6 * HIDDEN).chunk(6, dim=-1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [c.contiguous() for c in adaln_chunks]
    adaln_6 = torch.stack([shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp], dim=0).contiguous()

    # 2. Norm1 + segmented AdaLN modulation + ConvRot(256) quant
    # FP32 fused formula per PHASE0_CONTRACT.md §1.2
    h1_f32 = rms_norm_fp32(x_in, norm1_w, EPS)
    for a, b, r in mod_segments_list:
        h1_f32[a:b] = h1_f32[a:b] * (1.0 + scale_msa[r].float()) + shift_msa[r].float()
    _, norm1_mod_q, norm1_mod_scale = convrot_quant_fp32_ref(h1_f32, 256)

    # ComfyUI DiTBlock path for h1 (BF16 modulated)
    h1_comfy = F.rms_norm(x_in, (HIDDEN,), weight=norm1_w, eps=EPS)
    for a, b, r in mod_segments_list:
        h1_comfy[a:b].mul_(1.0 + scale_msa[r]).add_(shift_msa[r])

    # 3. QKV projection via comfy_kitchen HIP INT8
    qkv_out = hip_int8_linear(
        h1_comfy, qkv_w, qkv_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )

    # 4. Per-head QK RMSNorm + Partial Split-Half RoPE (rot_dim=96)
    q_raw, k_raw, v_raw = qkv_out.split(INNER, dim=-1)
    v_in = v_raw.view(S, H, D).contiguous()
    q_rope_4d, k_rope_4d = ck.rms_rope_split_half(
        q_raw.view(1, S, H, D).contiguous(),
        k_raw.view(1, S, H, D).contiguous(),
        rope_freqs_bf16,
        q_norm_w,
        k_norm_w,
        epsilon=EPS,
        rot_dim=96,
    )
    q_rope = q_rope_4d[0].contiguous()
    k_rope = k_rope_4d[0].contiguous()

    # 5. Dense Attention (exact FP32 softmax reference -> BF16) & Spark/Sol Attention (topk_ratio=0.2)
    scale_attn = D ** -0.5
    qf = q_rope.float().permute(1, 0, 2)  # [H, S, D]
    kf = k_rope.float().permute(1, 0, 2)  # [H, S, D]
    vf = v_in.float().permute(1, 0, 2)    # [H, S, D]
    scores_f32 = torch.bmm(qf, kf.transpose(1, 2)) * scale_attn
    probs_f32 = torch.softmax(scores_f32, dim=-1)
    attn_dense_out = torch.bmm(probs_f32, vf).permute(1, 0, 2).to(torch.bfloat16).reshape(S, INNER).contiguous()

    # Cross-check against PyTorch SDPA
    sdpa_out = F.scaled_dot_product_attention(
        q_rope.permute(1, 0, 2).unsqueeze(0),
        k_rope.permute(1, 0, 2).unsqueeze(0),
        v_in.permute(1, 0, 2).unsqueeze(0),
    ).squeeze(0).permute(1, 0, 2).reshape(S, INNER)
    print(f"[CHECK] Dense FP32 vs SDPA BF16: cos={cos_sim(sdpa_out, attn_dense_out):.6f}, relL2={rel_l2(sdpa_out, attn_dense_out):.6f}")

    attn_spark_4d = ck.sol_attn(
        q_rope.unsqueeze(0),
        k_rope.unsqueeze(0),
        v_in.unsqueeze(0),
        topk_ratio=0.2,
        sink_blocks=[0, 0],
        tail=True,
    )
    attn_spark_out = attn_spark_4d[0].reshape(S, INNER).contiguous()
    attn_spark_eager = eager_sol_attn(
        q_rope.unsqueeze(0),
        k_rope.unsqueeze(0),
        v_in.unsqueeze(0),
        topk_ratio=0.2,
        sink_blocks=[0, 0],
        tail=True,
    )[0].reshape(S, INNER).contiguous()
    print(f"[CHECK] Spark HIP vs Spark Eager: cos={cos_sim(attn_spark_out, attn_spark_eager):.6f}, relL2={rel_l2(attn_spark_out, attn_spark_eager):.6f}")

    # 6. Out projection + gated residual (Dense branch as canonical intermediate, plus Spark branch end-to-end)
    attn_proj_dense = hip_int8_linear(
        attn_dense_out, out_w, out_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    after_attn_res = x_in.clone()
    for a, b, r in mod_segments_list:
        after_attn_res[a:b].addcmul_(attn_proj_dense[a:b], gate_msa[r])

    # 7. Norm2 + segmented AdaLN + MLP (FC1 -> SwiGLU+ConvRot -> FC2) + gated residual
    h2_comfy = F.rms_norm(after_attn_res, (HIDDEN,), weight=norm2_w, eps=EPS)
    for a, b, r in mod_segments_list:
        h2_comfy[a:b].mul_(1.0 + scale_mlp[r]).add_(shift_mlp[r])

    fc1_out = hip_int8_linear(
        h2_comfy, fc1_w, fc1_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    gate_half, up_half = fc1_out.float().chunk(2, dim=-1)
    swiglu_f32 = F.silu(gate_half) * up_half
    _, swiglu_q, swiglu_scale = convrot_quant_fp32_ref(swiglu_f32, 256)

    mlp_out = hip_int8_linear(
        fc1_out, fc2_w, fc2_s, bias=None, out_dtype=torch.bfloat16,
        convrot=True, convrot_groupsize=256, input_act="swiglu"
    )
    block_out_dense = after_attn_res.clone()
    for a, b, r in mod_segments_list:
        block_out_dense[a:b].addcmul_(mlp_out[a:b], gate_mlp[r])

    # Full Spark branch end-to-end
    attn_proj_spark = hip_int8_linear(
        attn_spark_out, out_w, out_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    after_attn_spark = x_in.clone()
    for a, b, r in mod_segments_list:
        after_attn_spark[a:b].addcmul_(attn_proj_spark[a:b], gate_msa[r])
    h2_spark = F.rms_norm(after_attn_spark, (HIDDEN,), weight=norm2_w, eps=EPS)
    for a, b, r in mod_segments_list:
        h2_spark[a:b].mul_(1.0 + scale_mlp[r]).add_(shift_mlp[r])
    fc1_spark = hip_int8_linear(
        h2_spark, fc1_w, fc1_s, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    mlp_spark = hip_int8_linear(
        fc1_spark, fc2_w, fc2_s, bias=None, out_dtype=torch.bfloat16,
        convrot=True, convrot_groupsize=256, input_act="swiglu"
    )
    block_out_spark = after_attn_spark.clone()
    for a, b, r in mod_segments_list:
        block_out_spark[a:b].addcmul_(mlp_spark[a:b], gate_mlp[r])

    # 8. Compact 64-row FP32/BF16 dequantized-weight references & direct GEMM slices for T2 verification
    S_SUB = 64
    adaln_w_deq = dequantize_int8_convrot_weight_dtype(adaln_w, adaln_s, 64, 0)  # float32
    adaln_deq = F.linear(t_silu.float(), adaln_w_deq, adaln_b.float()).to(torch.bfloat16)

    qkv_w_deq = dequantize_int8_convrot_weight_dtype(qkv_w, qkv_s, 256, 0)
    qkv_deq64 = F.linear(h1_comfy[:S_SUB].float(), qkv_w_deq).to(torch.bfloat16)

    out_w_deq = dequantize_int8_convrot_weight_dtype(out_w, out_s, 256, 0)
    out_ck64 = attn_proj_dense[:S_SUB].contiguous()
    out_deq64 = F.linear(attn_dense_out[:S_SUB].float(), out_w_deq).to(torch.bfloat16)

    fc1_w_deq = dequantize_int8_convrot_weight_dtype(fc1_w, fc1_s, 256, 0)
    h2_sub = h2_comfy[:S_SUB].contiguous()
    fc1_deq64 = F.linear(h2_sub.float(), fc1_w_deq).to(torch.bfloat16)

    fc2_w_deq = dequantize_int8_convrot_weight_dtype(fc2_w, fc2_s, 256, 0)
    fc2_deq64 = F.linear(swiglu_f32[:S_SUB], fc2_w_deq).to(torch.bfloat16)

    print(f"[CHECK] GEMM CK vs DeqFP32 relL2: adaln={rel_l2(adaln_raw, adaln_deq):.5f}, "
          f"qkv={rel_l2(qkv_out[:S_SUB], qkv_deq64):.5f}, "
          f"out={rel_l2(out_ck64, out_deq64):.5f}, "
          f"fc1={rel_l2(fc1_out[:S_SUB], fc1_deq64):.5f}, "
          f"fc2={rel_l2(mlp_out[:S_SUB], fc2_deq64):.5f}")

    tensors = {
        "x_in": x_in.cpu(),
        "t_emb": t_emb.cpu(),
        "mod_segments": mod_segments.cpu(),
        "cos": cos_f32.cpu(),
        "sin": sin_f32.cpu(),
        "adaln_raw": adaln_raw.cpu(),
        "adaln_6": adaln_6.cpu(),
        "norm1_mod_q": norm1_mod_q.cpu(),
        "norm1_mod_scale": norm1_mod_scale.cpu(),
        "qkv_out": qkv_out.cpu(),
        "q_rope": q_rope.cpu(),
        "k_rope": k_rope.cpu(),
        "v_in": v_in.cpu(),
        "attn_dense_out": attn_dense_out.cpu(),
        "attn_spark_out": attn_spark_out.cpu(),
        "after_attn_res": after_attn_res.cpu(),
        "fc1_out": fc1_out.cpu(),
        "swiglu_q": swiglu_q.cpu(),
        "swiglu_scale": swiglu_scale.cpu(),
        "mlp_out": mlp_out.cpu(),
        "block_out_dense": block_out_dense.cpu(),
        "block_out_spark": block_out_spark.cpu(),
        # Auxiliary compact verification slices (< 9 MB total)
        "adaln_deq": adaln_deq.cpu(),
        "qkv_deq64": qkv_deq64.cpu(),
        "out_ck64": out_ck64.cpu(),
        "out_deq64": out_deq64.cpu(),
        "h2_mod64": h2_sub.cpu(),
        "fc1_deq64": fc1_deq64.cpu(),
        "fc2_deq64": fc2_deq64.cpu(),
    }

    for name, t in tensors.items():
        if t.is_floating_point():
            assert not torch.isnan(t).any(), f"NaN in {name}"
            assert not torch.isinf(t).any(), f"Inf in {name}"

    out_name = "oracle_b0_s1024_realt.safetensors" if use_real_time_embedder else "oracle_b0_s1024.safetensors"
    out_path = BUILD_DIR / out_name
    save_file(tensors, str(out_path))
    print(
        f"[OK] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB), zero NaN/Inf "
        f"(x_in norm={x_in.float().norm().item():.1f} -> dense_out norm={block_out_dense.float().norm().item():.1f}, "
        f"scale_mlp max={scale_mlp.float().abs().max().item():.4f}, gate_mlp max={gate_mlp.float().abs().max().item():.4f})."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-legacy", action="store_true", help="Regenerate existing oracle_hadamard and oracle_b0_s1024")
    args = parser.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print(f"[INFO] Running Oracle on {torch.cuda.get_device_name(device)}")
    if args.regen_legacy or not (BUILD_DIR / "oracle_hadamard.safetensors").exists():
        generate_hadamard_oracle(device)
    else:
        print(f"[SKIP] Preserving existing {BUILD_DIR / 'oracle_hadamard.safetensors'}")
    if args.regen_legacy or not (BUILD_DIR / "oracle_b0_s1024.safetensors").exists():
        generate_block0_oracle(device, use_real_time_embedder=False)
    else:
        print(f"[SKIP] Preserving existing {BUILD_DIR / 'oracle_b0_s1024.safetensors'}")
    generate_block0_oracle(device, use_real_time_embedder=True)


if __name__ == "__main__":
    main()
