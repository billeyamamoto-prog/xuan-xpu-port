#!/usr/bin/env python3
"""Generate Phase 1 P1-B PyTorch/ComfyUI gold reference Oracle.

Exports `build/oracle_p1b_modules.safetensors` covering:
  1. TimeEmbedder (FP32 sinusoid -> proj_in -> SiLU -> proj_out -> F32 & BF16)
  2. TokenRefiner (condition_proj -> 2x RefinerBlock -> final_norm, L_txt=256)
  3. Video PatchEmbed & Unpatchify (odd H/W padding test: [1, 24, 3, 15, 19])
     + Audio Pack/Embed & Unpack ([1, 32, 2, 64])
  4. 3-axis RoPE cos/sin from float64 position_ids [S=1024, 3] x rope.inv_freq [16]
  5. FinalLayer (FP32 island: SiLU(t_emb) -> adaln_proj -> BF16 modulate -> FP32 video_out & audio_out)
  6. Turbo v1.1 LoRA Fold on `blocks.0` (qkv_proj, out_proj, mlp.fc1, mlp.fc2):
     - Exact FP32 folded weights + comfy_kitchen ConvRot(256) requantized INT8 & weight_scale
     - Full `blocks.0` single-layer forward (Dense & Spark) with exact PyTorch LoRA weights
"""

import os
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import comfy_kitchen as ck
from comfy_kitchen.backends.eager import (
    dequantize_int8_convrot_weight,
    quantize_int8_convrot_weight,
)
from comfy_kitchen.backends.eager.sol_attn import sol_attn as eager_sol_attn
from comfy_kitchen.backends.hip import int8_linear as hip_int8_linear

# Add ComfyUI root so we can cross-check directly against comfy/ldm/minimax/model.py helpers
sys.path.insert(0, os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI")))
import comfy.ldm.common_dit
from comfy.ldm.minimax.model import (
    pack_audio,
    patchify_video,
    unpack_audio,
    unpatchify_video,
)

MODEL_PATH = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors")
LORA_PATH = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")
OUT_PATH = (Path(__file__).resolve().parent.parent / "build/oracle_p1b_modules.safetensors")


def build_realistic_positions_f64(s: int, device: torch.device) -> torch.Tensor:
    assert s == 1024
    pos = torch.zeros((s, 3), dtype=torch.float64, device=device)
    pos[0:150, 0] = torch.arange(150, dtype=torch.float64, device=device)
    pos[150:185, 0] = 150.0 + torch.arange(35, dtype=torch.float64, device=device)
    pos[150:185, 2] = -14.25
    pos[185:220, 0] = 150.0 + torch.arange(35, dtype=torch.float64, device=device)
    pos[185:220, 2] = 14.25

    hh = torch.linspace(-12.5, 12.5, 12, dtype=torch.float64, device=device)
    ww = torch.linspace(-16.5, 16.5, 16, dtype=torch.float64, device=device)
    gh, gw = torch.meshgrid(hh, ww, indexing="ij")
    pos[220:412, 0] = 186.0
    pos[220:412, 1] = gh.reshape(-1)
    pos[220:412, 2] = gw.reshape(-1)

    pos[412:476, 0] = 188.0 + torch.arange(64, dtype=torch.float64, device=device)
    pos[412:476, 2] = -15.125
    pos[476:540, 0] = 188.0 + torch.arange(64, dtype=torch.float64, device=device)
    pos[476:540, 2] = 15.125

    vh = torch.linspace(-14.125, 14.125, 11, dtype=torch.float64, device=device)
    vw = torch.linspace(-14.125, 14.125, 11, dtype=torch.float64, device=device)
    vgh, vgw = torch.meshgrid(vh, vw, indexing="ij")
    frame_hw = torch.stack([vgh.reshape(-1), vgw.reshape(-1)], dim=-1)
    for f in range(4):
        a = 540 + f * 121
        b = a + 121
        pos[a:b, 0] = 188.0 + f * (20.0 / 3.0)
        pos[a:b, 1:] = frame_hw
    return pos


@torch.no_grad()
def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "ROCm GPU required for comfy_kitchen Oracle generation"
    device = torch.device("cuda:0")
    print(f"[INFO] Generating P1-B Oracle on {torch.cuda.get_device_name(device)}")

    gen = torch.Generator(device="cpu").manual_seed(20261217)
    tensors: dict[str, torch.Tensor] = {}

    HIDDEN = 5376
    HEADS = 56
    HEAD_DIM = 128
    INNER = HEADS * HEAD_DIM
    FFN = 14336
    EPS = 1e-5

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as fm, safe_open(
        LORA_PATH, framework="pt", device="cpu"
    ) as fl:
        # ---------------- 1. TimeEmbedder ----------------
        t_vals = torch.tensor(
            [0.999, 0.9230769, 0.75, 0.50, 0.25, 0.08, 0.0, 1.0],
            dtype=torch.float32,
            device=device,
        )
        te_in_w = fm.get_tensor("time_embedder.proj_in.weight").to(device=device, dtype=torch.float32)
        te_in_b = fm.get_tensor("time_embedder.proj_in.bias").to(device=device, dtype=torch.float32)
        te_out_w = fm.get_tensor("time_embedder.proj_out.weight").to(device=device, dtype=torch.float32)
        te_out_b = fm.get_tensor("time_embedder.proj_out.bias").to(device=device, dtype=torch.float32)

        half_freq = te_in_w.shape[1] // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_freq, dtype=torch.float32, device=device) / half_freq
        )
        args = t_vals[:, None] * freqs[None]
        te_sinusoid = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        te_out_f32 = F.linear(F.silu(F.linear(te_sinusoid, te_in_w, te_in_b)), te_out_w, te_out_b)
        te_out_bf16 = te_out_f32.to(torch.bfloat16)

        tensors["te_t_in"] = t_vals.cpu().contiguous()
        tensors["te_out_f32"] = te_out_f32.cpu().contiguous()
        tensors["te_out_bf16"] = te_out_bf16.cpu().contiguous()

        # ---------------- 2. TokenRefiner (L_txt = 256) ----------------
        L_TXT = 256
        text_in = (torch.randn((L_TXT, 5120), generator=gen, dtype=torch.float32) * 0.8).to(
            device=device, dtype=torch.bfloat16
        )
        cond_w = fm.get_tensor("condition_proj.weight").to(device=device, dtype=torch.bfloat16)
        cond_b = fm.get_tensor("condition_proj.bias").to(device=device, dtype=torch.bfloat16)

        tr_x = F.linear(text_in, cond_w, cond_b)
        tensors["tr_cond_proj_out"] = tr_x.cpu().contiguous()

        for l_idx in range(2):
            p = f"token_refiner.blocks.{l_idx}."
            n1_w = fm.get_tensor(p + "norm1.weight").to(device=device, dtype=torch.bfloat16)
            n2_w = fm.get_tensor(p + "norm2.weight").to(device=device, dtype=torch.bfloat16)
            qkv_w = fm.get_tensor(p + "attn.qkv_proj.weight").to(device=device, dtype=torch.bfloat16)
            qn_w = fm.get_tensor(p + "attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
            kn_w = fm.get_tensor(p + "attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)
            out_w = fm.get_tensor(p + "attn.out_proj.weight").to(device=device, dtype=torch.bfloat16)
            fc1_w = fm.get_tensor(p + "mlp.fc1.weight").to(device=device, dtype=torch.bfloat16)
            fc2_w = fm.get_tensor(p + "mlp.fc2.weight").to(device=device, dtype=torch.bfloat16)

            h1 = F.rms_norm(tr_x, (HIDDEN,), weight=n1_w, eps=EPS)
            q, k, v = F.linear(h1, qkv_w, None).split(INNER, dim=-1)
            q = F.rms_norm(q.view(L_TXT, HEADS, HEAD_DIM), (HEAD_DIM,), weight=qn_w, eps=EPS)
            k = F.rms_norm(k.view(L_TXT, HEADS, HEAD_DIM), (HEAD_DIM,), weight=kn_w, eps=EPS)
            v = v.view(L_TXT, HEADS, HEAD_DIM)

            attn_out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
            ).squeeze(0).transpose(0, 1).reshape(L_TXT, INNER)
            tr_x = F.linear(attn_out, out_w, None) + tr_x

            h2 = F.rms_norm(tr_x, (HIDDEN,), weight=n2_w, eps=EPS)
            fc1_out = F.linear(h2, fc1_w, None)
            gate, up = fc1_out.chunk(2, dim=-1)
            mlp_in = F.silu(gate) * up
            tr_x = F.linear(mlp_in, fc2_w, None) + tr_x

        tr_final_w = fm.get_tensor("token_refiner.final_norm.weight").to(device=device, dtype=torch.bfloat16)
        tr_out = F.rms_norm(tr_x, (HIDDEN,), weight=tr_final_w, eps=EPS)

        tensors["tr_text_in"] = text_in.cpu().contiguous()
        tensors["tr_out_bf16"] = tr_out.cpu().contiguous()

        # ---------------- 3. PatchEmbed & Unpatch (Video + Audio) ----------------
        # Deliberately test odd H=15, W=19 to exercise pad_to_patch_size + crop!
        VT, VH, VW = 3, 15, 19
        video_in = torch.randn((1, 24, VT, VH, VW), generator=gen, dtype=torch.float32).to(device)
        video_padded = comfy.ldm.common_dit.pad_to_patch_size(video_in, (1, 2, 2))
        v_patches = patchify_video(video_padded, (1, 2, 2))
        vp_w = fm.get_tensor("video_patch_proj.weight").to(device=device, dtype=torch.float32)
        vp_b = fm.get_tensor("video_patch_proj.bias").to(device=device, dtype=torch.float32)
        v_proj_f32 = F.linear(v_patches, vp_w, vp_b)
        v_proj_bf16 = v_proj_f32.to(torch.bfloat16)

        # Unpatchify test on random output rows -> crop [:VT, :VH, :VW] and negate (-out)
        v_rows_test = torch.randn_like(v_patches)
        v_unpatch = -unpatchify_video(
            v_rows_test, video_padded.shape[2], video_padded.shape[3] // 2, video_padded.shape[4] // 2, 24, (1, 2, 2)
        )[:, :, :VT, :VH, :VW]

        TA = 64
        audio_in = torch.randn((1, 32, 2, TA), generator=gen, dtype=torch.float32).to(device)
        a_packed = pack_audio(audio_in)
        ap_w = fm.get_tensor("audio_patch_proj.weight").to(device=device, dtype=torch.float32)
        ap_b = fm.get_tensor("audio_patch_proj.bias").to(device=device, dtype=torch.float32)
        a_proj_f32 = F.linear(a_packed, ap_w, ap_b)
        a_proj_bf16 = a_proj_f32.to(torch.bfloat16)

        a_rows_test = torch.randn_like(a_packed)
        a_unpack = -unpack_audio(a_rows_test, ch=2)

        tensors["video_in_f32"] = video_in.cpu().contiguous()
        tensors["video_patches_f32"] = v_patches.cpu().contiguous()
        tensors["video_proj_f32"] = v_proj_f32.cpu().contiguous()
        tensors["video_proj_bf16"] = v_proj_bf16.cpu().contiguous()
        tensors["video_rows_test_f32"] = v_rows_test.cpu().contiguous()
        tensors["video_unpatch_neg_f32"] = v_unpatch.cpu().contiguous()

        tensors["audio_in_f32"] = audio_in.cpu().contiguous()
        tensors["audio_packed_f32"] = a_packed.cpu().contiguous()
        tensors["audio_proj_f32"] = a_proj_f32.cpu().contiguous()
        tensors["audio_proj_bf16"] = a_proj_bf16.cpu().contiguous()
        tensors["audio_rows_test_f32"] = a_rows_test.cpu().contiguous()
        tensors["audio_unpack_neg_f32"] = a_unpack.cpu().contiguous()

        # ---------------- 4. 3-axis RoPE cos/sin ----------------
        S = 1024
        pos_f64 = build_realistic_positions_f64(S, device)
        inv_freq = fm.get_tensor("rope.inv_freq").to(device=device, dtype=torch.float32)
        pos_f32 = pos_f64.to(torch.float32)
        per_axis = pos_f32.unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        rope_half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
        rope_cos = torch.cos(rope_half).contiguous()
        rope_sin = torch.sin(rope_half).contiguous()

        tensors["rope_pos_f64"] = pos_f64.cpu().contiguous()
        tensors["rope_cos_f32"] = rope_cos.cpu().contiguous()
        tensors["rope_sin_f32"] = rope_sin.cpu().contiguous()

        # ---------------- 5. FinalLayer (FP32 Island) ----------------
        M = 3
        t_b0 = torch.tensor([0.85, 0.50, 0.0], dtype=torch.float32, device=device)
        args_b0 = t_b0[:, None] * freqs[None]
        emb_b0 = torch.cat([torch.cos(args_b0), torch.sin(args_b0)], dim=-1)
        t_emb_b0 = F.linear(F.silu(F.linear(emb_b0, te_in_w, te_in_b)), te_out_w, te_out_b).to(torch.bfloat16)

        token_slope = torch.linspace(0.5, 1.5, S, dtype=torch.float32, device=device).unsqueeze(-1)
        x_seq = (torch.randn((S, HIDDEN), generator=gen, dtype=torch.float32).to(device) * token_slope).to(
            torch.bfloat16
        )

        fl_norm_w = fm.get_tensor("final_layer.norm.weight").to(device=device, dtype=torch.bfloat16)
        fl_adaln_w = fm.get_tensor("final_layer.adaln_proj.linear.weight").to(device=device, dtype=torch.bfloat16)
        fl_adaln_b = fm.get_tensor("final_layer.adaln_proj.linear.bias").to(device=device, dtype=torch.bfloat16)
        fl_vid_w = fm.get_tensor("final_layer.video_out.weight").to(device=device, dtype=torch.float32)
        fl_vid_b = fm.get_tensor("final_layer.video_out.bias").to(device=device, dtype=torch.float32)
        fl_aud_w = fm.get_tensor("final_layer.audio_out.weight").to(device=device, dtype=torch.float32)
        fl_aud_b = fm.get_tensor("final_layer.audio_out.bias").to(device=device, dtype=torch.float32)

        fl_adaln_out = F.linear(F.silu(t_emb_b0), fl_adaln_w, fl_adaln_b).view(M, 2 * HIDDEN)
        fl_shift, fl_scale = fl_adaln_out.chunk(2, dim=-1)

        # audio_seg = (412, 540, row=1), video_seg = (540, 1024, row=0) matching model.py L852-858
        h_vid_mod = (
            F.rms_norm(x_seq[540:1024], (HIDDEN,), weight=fl_norm_w, eps=EPS) * (1.0 + fl_scale[0]) + fl_shift[0]
        ).to(torch.float32)
        fl_video_out = F.linear(h_vid_mod, fl_vid_w, fl_vid_b)

        h_aud_mod = (
            F.rms_norm(x_seq[412:540], (HIDDEN,), weight=fl_norm_w, eps=EPS) * (1.0 + fl_scale[1]) + fl_shift[1]
        ).to(torch.float32)
        fl_audio_out = F.linear(h_aud_mod, fl_aud_w, fl_aud_b)

        tensors["x_seq_bf16"] = x_seq.cpu().contiguous()
        tensors["t_emb_b0_bf16"] = t_emb_b0.cpu().contiguous()
        tensors["fl_video_out_f32"] = fl_video_out.cpu().contiguous()
        tensors["fl_audio_out_f32"] = fl_audio_out.cpu().contiguous()

        # ---------------- 6. Turbo v1.1 LoRA Fold on blocks.0 ----------------
        STRENGTH = 1.0
        proj_names = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
        folded_w_f32: dict[str, torch.Tensor] = {}
        folded_q_i8: dict[str, torch.Tensor] = {}
        folded_s_f32: dict[str, torch.Tensor] = {}

        for pn in proj_names:
            w_q = fm.get_tensor(f"blocks.0.{pn}.weight").to(device=device)
            w_s = fm.get_tensor(f"blocks.0.{pn}.weight_scale").to(device=device, dtype=torch.float32)
            w_orig_f32 = dequantize_int8_convrot_weight(w_q, w_s, 256).float()

            lp = f"diffusion_model.blocks.0.{pn}"
            alpha = float(fl.get_tensor(f"{lp}.alpha").item())
            lora_a = fl.get_tensor(f"{lp}.lora_A.weight").to(device=device, dtype=torch.bfloat16)
            lora_b = fl.get_tensor(f"{lp}.lora_B.weight").to(device=device, dtype=torch.bfloat16)
            rank = lora_a.shape[0]
            scale_factor = (alpha / rank) * STRENGTH

            delta_f32 = torch.matmul(lora_b.float(), lora_a.float()) * scale_factor
            w_new_f32 = (w_orig_f32 + delta_f32).contiguous()
            q_new, s_new = quantize_int8_convrot_weight(w_new_f32, 256)
            s_new_1d = s_new.reshape(-1).contiguous()

            folded_w_f32[pn] = w_new_f32
            folded_q_i8[pn] = q_new.contiguous()
            folded_s_f32[pn] = s_new_1d

            short = pn.replace(".", "_")
            tensors[f"b0_lora_{short}_w_f32_head256"] = w_new_f32[:256].cpu().contiguous()
            tensors[f"b0_lora_{short}_q_i8"] = q_new.cpu()
            tensors[f"b0_lora_{short}_scale_f32"] = s_new_1d.cpu()
            w_deq_chk = dequantize_int8_convrot_weight(q_new, s_new, 256).float()
            cos_q = float(F.cosine_similarity(w_deq_chk.reshape(1, -1), w_new_f32.reshape(1, -1)).item())
            rl2_q = float(torch.linalg.vector_norm(w_deq_chk - w_new_f32) / torch.linalg.vector_norm(w_new_f32))
            print(
                f"  [LoRA {pn}] shape={tuple(w_new_f32.shape)}, rank={rank}, alpha={alpha}, "
                f"delta_absmax={delta_f32.abs().max().item():.5f}, ck_requant cos={cos_q:.6f} relL2={rl2_q:.6f}"
            )

        # Run full PyTorch blocks.0 forward with exact FP32 LoRA-folded weights (unquantized LoRA reference!)
        norm1_w = fm.get_tensor("blocks.0.norm1.weight").to(device=device, dtype=torch.bfloat16)
        norm2_w = fm.get_tensor("blocks.0.norm2.weight").to(device=device, dtype=torch.bfloat16)
        q_norm_w = fm.get_tensor("blocks.0.attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
        k_norm_w = fm.get_tensor("blocks.0.attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)
        adaln_w = fm.get_tensor("blocks.0.adaln_proj.linear.weight").to(device=device)
        adaln_s = fm.get_tensor("blocks.0.adaln_proj.linear.weight_scale").to(device=device, dtype=torch.float32)
        adaln_b = fm.get_tensor("blocks.0.adaln_proj.linear.bias").to(device=device, dtype=torch.bfloat16)

        mod_segments_list = [
            (0, 150, 1),
            (150, 220, 8),
            (220, 412, 6),
            (412, 540, 5),
            (540, 1024, 0),
        ]
        tensors["b0_mod_segments"] = torch.tensor(mod_segments_list, dtype=torch.int32)

        adaln_raw = hip_int8_linear(
            F.silu(t_emb_b0), adaln_w, adaln_s, bias=adaln_b, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=64
        )
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_raw.view(M * 3, 6 * HIDDEN).chunk(6, dim=-1)

        h1 = F.rms_norm(x_seq, (HIDDEN,), weight=norm1_w, eps=EPS)
        for a, b, r in mod_segments_list:
            h1[a:b] = h1[a:b] * (1.0 + scale_msa[r]) + shift_msa[r]

        # Exact PyTorch BF16/FP32 LoRA linear (base dequantized + FP32 LoRA delta)
        qkv_out = F.linear(h1.float(), folded_w_f32["attn.qkv_proj"], None).to(torch.bfloat16)
        q_raw, k_raw, v_raw = qkv_out.split(INNER, dim=-1)
        rope_freqs_bf16 = (
            torch.stack([rope_cos, -rope_sin, rope_sin, rope_cos], dim=-1)
            .reshape(1, S, 1, 48, 2, 2)
            .to(torch.bfloat16)
        )
        q_rope_4d, k_rope_4d = ck.rms_rope_split_half(
            q_raw.view(1, S, HEADS, HEAD_DIM).contiguous(),
            k_raw.view(1, S, HEADS, HEAD_DIM).contiguous(),
            rope_freqs_bf16,
            q_norm_w,
            k_norm_w,
            epsilon=EPS,
            rot_dim=96,
        )
        q_rope = q_rope_4d[0].contiguous()
        k_rope = k_rope_4d[0].contiguous()
        v_in = v_raw.view(S, HEADS, HEAD_DIM).contiguous()

        # Dense Attention -> Out -> Res1 -> Norm2 -> FC1 -> SwiGLU -> FC2 -> Res2
        attn_dense = (
            F.scaled_dot_product_attention(
                q_rope.permute(1, 0, 2).unsqueeze(0),
                k_rope.permute(1, 0, 2).unsqueeze(0),
                v_in.permute(1, 0, 2).unsqueeze(0),
            )
            .squeeze(0)
            .permute(1, 0, 2)
            .reshape(S, INNER)
        )
        out_dense = F.linear(attn_dense.float(), folded_w_f32["attn.out_proj"], None).to(torch.bfloat16)
        x_after_attn = x_seq.clone()
        for a, b, r in mod_segments_list:
            x_after_attn[a:b] = x_after_attn[a:b] + out_dense[a:b] * gate_msa[r]

        h2 = F.rms_norm(x_after_attn, (HIDDEN,), weight=norm2_w, eps=EPS)
        for a, b, r in mod_segments_list:
            h2[a:b] = h2[a:b] * (1.0 + scale_mlp[r]) + shift_mlp[r]
        fc1_out = F.linear(h2.float(), folded_w_f32["mlp.fc1"], None).to(torch.bfloat16)
        g, u = fc1_out.chunk(2, dim=-1)
        swiglu = F.silu(g) * u
        fc2_out = F.linear(swiglu.float(), folded_w_f32["mlp.fc2"], None).to(torch.bfloat16)
        x_out_dense = x_after_attn.clone()
        for a, b, r in mod_segments_list:
            x_out_dense[a:b] = x_out_dense[a:b] + fc2_out[a:b] * gate_mlp[r]

        # Spark(20%) Attention path (ck.sol_attn expects [B, S, H, D], sink_blocks=[0,0], tail=True)
        attn_spark = ck.sol_attn(
            q_rope.unsqueeze(0),
            k_rope.unsqueeze(0),
            v_in.unsqueeze(0),
            topk_ratio=0.2,
            sink_blocks=[0, 0],
            tail=True,
        )[0].reshape(S, INNER).contiguous()
        out_spark = F.linear(attn_spark.float(), folded_w_f32["attn.out_proj"], None).to(torch.bfloat16)
        x_after_spark = x_seq.clone()
        for a, b, r in mod_segments_list:
            x_after_spark[a:b] = x_after_spark[a:b] + out_spark[a:b] * gate_msa[r]
        h2_sp = F.rms_norm(x_after_spark, (HIDDEN,), weight=norm2_w, eps=EPS)
        for a, b, r in mod_segments_list:
            h2_sp[a:b] = h2_sp[a:b] * (1.0 + scale_mlp[r]) + shift_mlp[r]
        fc1_sp = F.linear(h2_sp.float(), folded_w_f32["mlp.fc1"], None).to(torch.bfloat16)
        gs, us = fc1_sp.chunk(2, dim=-1)
        fc2_sp = F.linear((F.silu(gs) * us).float(), folded_w_f32["mlp.fc2"], None).to(torch.bfloat16)
        x_out_spark = x_after_spark.clone()
        for a, b, r in mod_segments_list:
            x_out_spark[a:b] = x_out_spark[a:b] + fc2_sp[a:b] * gate_mlp[r]

        tensors["b0_lora_out_dense_bf16"] = x_out_dense.cpu().contiguous()
        tensors["b0_lora_out_spark_bf16"] = x_out_spark.cpu().contiguous()

    save_file(tensors, str(OUT_PATH))
    print(f"[OK] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / (1024 * 1024):.2f} MiB, {len(tensors)} tensors)")


if __name__ == "__main__":
    main()
