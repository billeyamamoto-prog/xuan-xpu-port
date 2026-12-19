#include "r9700/paths.hpp"
#include "h3_controlnet.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CHECK_GATE(cond, msg)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::cerr << "[GATE FAIL] " << __FILE__ << ":" << __LINE__ << " - "      \
                      << (msg) << " (" #cond ")\n";                                  \
            return false;                                                            \
        }                                                                            \
    } while (0)

namespace {

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(fs::path p) : path(std::move(p)) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct ParityMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 1e9;
    double max_abs = 1e9;
};

ParityMetrics compute_parity(const std::vector<float>& a, const std::vector<float>& b) {
    ParityMetrics m{};
    if (a.size() != b.size() || a.empty()) {
        return m;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double diff_sq = 0.0;
    double max_err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = va - vb;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff_sq += d * d;
        const double ad = std::fabs(d);
        if (ad > max_err) {
            max_err = ad;
        }
    }
    const double denom_cos = std::sqrt(na) * std::sqrt(nb);
    m.cos_sim = denom_cos > 0.0 ? (dot / denom_cos) : 1.0;
    m.rel_l2 = nb > 0.0 ? (std::sqrt(diff_sq) / std::sqrt(nb)) : std::sqrt(diff_sq);
    m.max_abs = max_err;
    return m;
}

double l2_distance(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return 1e9;
    }
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s);
}

bool read_f32_entry(
    const r9700::SafetensorsMmap& st,
    const std::string& key,
    std::vector<float>* out) {
    if (!st.has(key)) {
        return false;
    }
    const auto& e = st.at(key);
    if (e.dtype != r9700::DType::F32 || e.host_ptr == nullptr) {
        return false;
    }
    const size_t n = e.nbytes() / sizeof(float);
    out->resize(n);
    std::memcpy(out->data(), e.host_ptr, n * sizeof(float));
    return true;
}

size_t directory_total_bytes(const fs::path& dir) {
    size_t total = 0;
    std::error_code ec;
    if (!fs::exists(dir, ec)) {
        return 0;
    }
    for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) {
            total += static_cast<size_t>(entry.file_size(ec));
        }
    }
    return total;
}

bool generate_pytorch_oracle_artifacts(const fs::path& out_dir) {
    const fs::path py_script = out_dir / "gen_cn_oracle.py";
    {
        std::ofstream ofs(py_script);
        CHECK_GATE(ofs.good(), "Failed to write temporary PyTorch oracle script");
        ofs << R"PY(
import os
import sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

out_dir = sys.argv[1]
torch.manual_seed(20261219)

# -------------------------------------------------------------------------
# 1. Realistic mini Fun-ControlNet Union 2.0 checkpoint (BF16 lossless)
#    4 control blocks [0, 1, 2, 3] -> main blocks [0, 4, 8, 12]
#    hidden_dim=64, out_hidden_dim=96, in_channels=8, patch=(1,2,2)->32
#    cond_dim=48, num_heads=4, head_dim=16, ffn_dim=128 (SwiGLU)
# -------------------------------------------------------------------------
D = 64
D_out = 96
C_in = 8
pt, ph, pw = 1, 2, 2
P = C_in * pt * ph * pw
C_cond = 48
H = 4
Dh = 16
F_dim = 128
num_blocks = 4
inj_map = [0, 4, 8, 12]

cn_tensors = {}
cn_tensors["control_patch_embed.weight"] = (torch.randn(D, C_in, pt, ph, pw) * 0.08).to(torch.bfloat16)
cn_tensors["control_patch_embed.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)
cn_tensors["control_union_embed.weight"] = (torch.randn(5, D) * 0.05).to(torch.bfloat16)
cn_tensors["before_proj.weight"] = (torch.randn(D, D) * 0.08).to(torch.bfloat16)
cn_tensors["before_proj.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)

for i in range(num_blocks):
    bp = f"control_blocks.{i}."
    cn_tensors[bp + "adaln.weight"] = (torch.randn(6 * D, C_cond) * 0.06).to(torch.bfloat16)
    cn_tensors[bp + "adaln.bias"] = (torch.randn(6 * D) * 0.03).to(torch.bfloat16)
    cn_tensors[bp + "scale_shift_table"] = (torch.randn(6 * D) * 0.04).to(torch.bfloat16)

    cn_tensors[bp + "attn.q.weight"] = (torch.randn(D, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "attn.q.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "attn.k.weight"] = (torch.randn(D, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "attn.k.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "attn.v.weight"] = (torch.randn(D, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "attn.v.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "attn.out.weight"] = (torch.randn(D, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "attn.out.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "attn.norm_q.weight"] = (1.0 + torch.randn(Dh) * 0.05).to(torch.bfloat16)
    cn_tensors[bp + "attn.norm_k.weight"] = (1.0 + torch.randn(Dh) * 0.05).to(torch.bfloat16)

    cn_tensors[bp + "ffn.gate.weight"] = (torch.randn(F_dim, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "ffn.gate.bias"] = (torch.randn(F_dim) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "ffn.up.weight"] = (torch.randn(F_dim, D) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "ffn.up.bias"] = (torch.randn(F_dim) * 0.02).to(torch.bfloat16)
    cn_tensors[bp + "ffn.down.weight"] = (torch.randn(D, F_dim) * 0.08).to(torch.bfloat16)
    cn_tensors[bp + "ffn.down.bias"] = (torch.randn(D) * 0.02).to(torch.bfloat16)

    cn_tensors[f"after_proj.{i}.weight"] = (torch.randn(D_out, D) * 0.07).to(torch.bfloat16)
    cn_tensors[f"after_proj.{i}.bias"] = (torch.randn(D_out) * 0.01).to(torch.bfloat16)

cn_path = os.path.join(out_dir, "oracle_cn_bf16.safetensors")
save_file(
    cn_tensors,
    cn_path,
    metadata={
        "control_injection_map": "[0, 4, 8, 12]",
        "num_heads": str(H),
        "head_dim": str(Dh),
    },
)

# Reload exact BF16 weights from safetensors for lossless PyTorch CPU reference
w = {k: v.to(torch.float32) for k, v in load_file(cn_path).items()}

T_dim, H_dim, W_dim = 2, 6, 4  # gt=2, gh=3, gw=2 -> seq_len = 12
S = (T_dim // pt) * (H_dim // ph) * (W_dim // pw)
assert S == 12

main_hidden = torch.randn(S, D, dtype=torch.float32) * 0.5
temb = torch.randn(C_cond, dtype=torch.float32) * 0.4

canny_cthw = torch.randn(C_in, T_dim, H_dim, W_dim, dtype=torch.float32) * 0.6
depth_tokens = torch.randn(S, P, dtype=torch.float32) * 0.5
pose_cthw = torch.randn(C_in, T_dim, H_dim, W_dim, dtype=torch.float32) * 0.4
tile_tokens = torch.randn(S, P, dtype=torch.float32) * 0.3
inpaint_cthw = torch.randn(C_in, T_dim, H_dim, W_dim, dtype=torch.float32) * 0.7
inpaint_mask = torch.tensor([1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.25, 1.0, 0.0, 1.0], dtype=torch.float32)

scales = [0.85, 0.60, 0.45, 0.35, 0.75]
global_scale = 0.90

def conv3d_patch_embed(vol_cthw, mask_seq=None):
    x = vol_cthw.unsqueeze(0)
    if mask_seq is not None:
        m3d = mask_seq.view(1, 1, T_dim // pt, H_dim // ph, W_dim // pw)
        m3d = m3d.repeat_interleave(pt, dim=2).repeat_interleave(ph, dim=3).repeat_interleave(pw, dim=4)
        x = x * m3d
    y = F.conv3d(x, w["control_patch_embed.weight"], w["control_patch_embed.bias"], stride=(pt, ph, pw))
    return y.flatten(2).transpose(1, 2).squeeze(0)

def token_patch_embed(tok_sp):
    w2d = w["control_patch_embed.weight"].view(D, P)
    return F.linear(tok_sp, w2d, w["control_patch_embed.bias"])

u_emb = w["control_union_embed.weight"]
c_fused = torch.zeros(S, D, dtype=torch.float32)
c_fused = c_fused + scales[0] * (conv3d_patch_embed(canny_cthw) + u_emb[0].unsqueeze(0))
c_fused = c_fused + scales[1] * (token_patch_embed(depth_tokens) + u_emb[1].unsqueeze(0))
c_fused = c_fused + scales[2] * (conv3d_patch_embed(pose_cthw) + u_emb[2].unsqueeze(0))
c_fused = c_fused + scales[3] * (token_patch_embed(tile_tokens) + u_emb[3].unsqueeze(0))
c_fused = c_fused + scales[4] * (conv3d_patch_embed(inpaint_cthw, inpaint_mask) + u_emb[4].unsqueeze(0))

h = F.linear(c_fused, w["before_proj.weight"], w["before_proj.bias"]) + main_hidden

def rmsnorm_head(x_sd, nw):
    xh = x_sd.view(S, H, Dh)
    rms = torch.rsqrt(xh.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xh * rms * nw.view(1, 1, Dh)).view(S, D)

ref_residuals = {}
for i in range(num_blocks):
    bp = f"control_blocks.{i}."
    mod = F.linear(F.silu(temb).unsqueeze(0), w[bp + "adaln.weight"], w[bp + "adaln.bias"]).squeeze(0)
    mod = mod + w[bp + "scale_shift_table"]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=0)

    norm1 = F.layer_norm(h, (D,), eps=1e-6) * (1.0 + scale_msa.unsqueeze(0)) + shift_msa.unsqueeze(0)
    q = rmsnorm_head(F.linear(norm1, w[bp + "attn.q.weight"], w[bp + "attn.q.bias"]), w[bp + "attn.norm_q.weight"])
    k = rmsnorm_head(F.linear(norm1, w[bp + "attn.k.weight"], w[bp + "attn.k.bias"]), w[bp + "attn.norm_k.weight"])
    v = F.linear(norm1, w[bp + "attn.v.weight"], w[bp + "attn.v.bias"])

    qh = q.view(1, S, H, Dh).transpose(1, 2)
    kh = k.view(1, S, H, Dh).transpose(1, 2)
    vh = v.view(1, S, H, Dh).transpose(1, 2)
    attn = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).contiguous().view(S, D)
    attn_out = F.linear(attn, w[bp + "attn.out.weight"], w[bp + "attn.out.bias"])
    h = h + gate_msa.unsqueeze(0) * attn_out

    norm2 = F.layer_norm(h, (D,), eps=1e-6) * (1.0 + scale_mlp.unsqueeze(0)) + shift_mlp.unsqueeze(0)
    ffn_g = F.silu(F.linear(norm2, w[bp + "ffn.gate.weight"], w[bp + "ffn.gate.bias"]))
    ffn_u = F.linear(norm2, w[bp + "ffn.up.weight"], w[bp + "ffn.up.bias"])
    ffn_d = F.linear(ffn_g * ffn_u, w[bp + "ffn.down.weight"], w[bp + "ffn.down.bias"])
    h = h + gate_mlp.unsqueeze(0) * ffn_d

    after = F.linear(h, w[f"after_proj.{i}.weight"], w[f"after_proj.{i}.bias"]) * global_scale
    ref_residuals[f"ref_res_block_{inj_map[i]}"] = after.contiguous()

io_tensors = {
    "main_hidden": main_hidden.contiguous(),
    "temb": temb.contiguous(),
    "canny_cthw": canny_cthw.contiguous(),
    "depth_tokens": depth_tokens.contiguous(),
    "pose_cthw": pose_cthw.contiguous(),
    "tile_tokens": tile_tokens.contiguous(),
    "inpaint_cthw": inpaint_cthw.contiguous(),
    "inpaint_mask": inpaint_mask.contiguous(),
    **ref_residuals,
}
save_file(io_tensors, os.path.join(out_dir, "oracle_io.safetensors"))

# -------------------------------------------------------------------------
# 2. Second variant checkpoint: 5 sparse blocks [0, 2, 4, 6, 8], prefixed
#    with 'model.diffusion_model.', 2D patch_embed, fused QKV, GELU FFN,
#    and strict ZERO-INIT after_proj for zero-perturbation invariance.
# -------------------------------------------------------------------------
D2 = 48
P2 = 24  # in_channels=6, patch=(1,2,2)
F2 = 96
C2 = 32
z_tensors = {}
conv_pref = "model.diffusion_model."
z_tensors[conv_pref + "control_patch_embed.weight"] = (torch.randn(D2, P2) * 0.08).to(torch.float32)
z_tensors[conv_pref + "control_patch_embed.bias"] = (torch.randn(D2) * 0.02).to(torch.float32)
z_tensors[conv_pref + "before_proj.weight"] = (torch.randn(D2, D2) * 0.08).to(torch.float32)

sparse_blocks = [0, 2, 4, 6, 8]
for li, bi in enumerate(sparse_blocks):
    bp = f"{conv_pref}control_blocks.{bi}."
    z_tensors[bp + "adaln_modulation.1.weight"] = (torch.randn(6 * D2, C2) * 0.05).to(torch.float32)
    z_tensors[bp + "adaln_modulation.1.bias"] = (torch.randn(6 * D2) * 0.02).to(torch.float32)
    z_tensors[bp + "attn.qkv.weight"] = (torch.randn(3 * D2, D2) * 0.07).to(torch.float32)
    z_tensors[bp + "attn.qkv.bias"] = (torch.randn(3 * D2) * 0.01).to(torch.float32)
    z_tensors[bp + "attn.proj.weight"] = (torch.randn(D2, D2) * 0.07).to(torch.float32)
    z_tensors[bp + "ffn.fc1.weight"] = (torch.randn(F2, D2) * 0.07).to(torch.float32)
    z_tensors[bp + "ffn.fc1.bias"] = (torch.randn(F2) * 0.01).to(torch.float32)
    z_tensors[bp + "ffn.fc2.weight"] = (torch.randn(D2, F2) * 0.07).to(torch.float32)
    z_tensors[bp + "ffn.fc2.bias"] = (torch.randn(D2) * 0.01).to(torch.float32)
    # Strict zero-init after_proj
    z_tensors[f"{conv_pref}after_proj.{li}.weight"] = torch.zeros(D2, D2, dtype=torch.float32)
    z_tensors[f"{conv_pref}after_proj.{li}.bias"] = torch.zeros(D2, dtype=torch.float32)

save_file(
    z_tensors,
    os.path.join(out_dir, "zero_init_5blk.safetensors"),
    metadata={"in_channels": "6", "patch_t": "1", "patch_h": "2", "patch_w": "2"},
)

# -------------------------------------------------------------------------
# 3. Invalid pruned AdaLN checkpoint (2 * hidden_dim instead of 6 * hidden_dim)
# -------------------------------------------------------------------------
bad_tensors = {
    "control_patch_embed.weight": torch.randn(32, 16, dtype=torch.float32),
    "control_blocks.0.adaln.weight": torch.randn(2 * 32, 16, dtype=torch.float32),
    "control_blocks.0.attn.qkv.weight": torch.randn(3 * 32, 32, dtype=torch.float32),
    "control_blocks.0.attn.out.weight": torch.randn(32, 32, dtype=torch.float32),
    "control_blocks.0.ffn.up.weight": torch.randn(64, 32, dtype=torch.float32),
    "control_blocks.0.ffn.down.weight": torch.randn(32, 64, dtype=torch.float32),
    "after_proj.0.weight": torch.zeros(32, 32, dtype=torch.float32),
}
save_file(bad_tensors, os.path.join(out_dir, "pruned_invalid.safetensors"))
)PY";
    }

    std::ostringstream cmd;
    cmd << "HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= "
        << r9700::default_python_exe() << " "
        << "'" << py_script.string() << "' "
        << "'" << out_dir.string() << "'";
    const int rc = std::system(cmd.str().c_str());
    CHECK_GATE(rc == 0, "CPU PyTorch reference generator exited with non-zero status");

    const size_t total_bytes = directory_total_bytes(out_dir);
    std::cout << "[Oracle] Temp synthetic artifacts total size: "
              << (static_cast<double>(total_bytes) / 1024.0) << " KiB (< 5 MiB limit)\n";
    CHECK_GATE(total_bytes > 0 && total_bytes < 5ULL * 1024ULL * 1024ULL,
               "Temporary synthetic artifacts must be < 5 MiB");
    return true;
}

bool test_dynamic_probing(const fs::path& tmp_dir) {
    using namespace r9700::h3;

    // 1. Probe 4-block BF16 Union checkpoint
    ControlNetProbedSpec spec4{};
    std::string err;
    CHECK_GATE(
        probe_controlnet_spec_from_file(
            (tmp_dir / "oracle_cn_bf16.safetensors").string(), &spec4, 0, &err),
        "probe_controlnet_spec_from_file(oracle_cn_bf16) failed: " + err);
    CHECK_GATE(spec4.num_control_blocks == 4, "Expected 4 probed control blocks");
    CHECK_GATE(spec4.hidden_dim == 64, "Expected hidden_dim == 64");
    CHECK_GATE(spec4.out_hidden_dim == 96, "Expected out_hidden_dim == 96");
    CHECK_GATE(spec4.in_channels == 8, "Expected in_channels == 8");
    CHECK_GATE(spec4.patch_t == 1 && spec4.patch_h == 2 && spec4.patch_w == 2,
               "Expected patch (1,2,2)");
    CHECK_GATE(spec4.patch_in_dim == 32, "Expected patch_in_dim == 32");
    CHECK_GATE(spec4.cond_dim == 48, "Expected cond_dim == 48");
    CHECK_GATE(spec4.num_heads == 4 && spec4.head_dim == 16, "Expected 4 heads x 16 dim");
    CHECK_GATE(spec4.ffn_dim == 128 && spec4.ffn_is_swiglu, "Expected SwiGLU FFN dim 128");
    CHECK_GATE(spec4.has_union_embed && spec4.num_union_modes == 5, "Expected 5 Union modes");
    CHECK_GATE(spec4.supported_union_mask == 0x1Fu, "Expected all 5 Union modes enabled");
    CHECK_GATE(spec4.has_before_proj && spec4.has_qk_norm, "Expected before_proj and qk_norm");
    CHECK_GATE(spec4.weight_elem_bytes == 2, "Expected BF16 2-byte weight element size");
    const std::vector<int> expected_map4 = {0, 4, 8, 12};
    CHECK_GATE(spec4.injection_block_map == expected_map4, "Expected metadata injection map [0,4,8,12]");

    // 2. Probe 5-block sparse F32 checkpoint with 'model.diffusion_model.' prefix & num_main_blocks=50
    ControlNetProbedSpec spec5{};
    CHECK_GATE(
        probe_controlnet_spec_from_file(
            (tmp_dir / "zero_init_5blk.safetensors").string(), &spec5, 50, &err),
        "probe_controlnet_spec_from_file(zero_init_5blk) failed: " + err);
    CHECK_GATE(spec5.num_control_blocks == 5, "Expected 5 probed control blocks (no hardcoded count)");
    const std::vector<int> expected_idx5 = {0, 2, 4, 6, 8};
    const std::vector<int> expected_map5 = {0, 10, 20, 30, 40};
    CHECK_GATE(spec5.block_indices == expected_idx5, "Expected sparse block indices [0,2,4,6,8]");
    CHECK_GATE(spec5.injection_block_map == expected_map5, "Expected strided map [0,10,20,30,40]");
    CHECK_GATE(spec5.hidden_dim == 48 && spec5.out_hidden_dim == 48, "Expected hidden_dim == 48");
    CHECK_GATE(spec5.in_channels == 6 && spec5.patch_in_dim == 24, "Expected in_channels=6, patch_in=24");
    CHECK_GATE(!spec5.ffn_is_swiglu && spec5.ffn_dim == 96, "Expected GELU FFN dim 96");
    CHECK_GATE(spec5.weight_elem_bytes == 4, "Expected F32 4-byte weight element size");

    // 3. Mode parser coverage
    ControlMode parsed = ControlMode::Canny;
    CHECK_GATE(parse_control_mode("canny", &parsed) && parsed == ControlMode::Canny, "Parse canny");
    CHECK_GATE(parse_control_mode("Depth", &parsed) && parsed == ControlMode::Depth, "Parse depth");
    CHECK_GATE(parse_control_mode("dwpose", &parsed) && parsed == ControlMode::Pose, "Parse pose");
    CHECK_GATE(parse_control_mode("Tile", &parsed) && parsed == ControlMode::Tile, "Parse tile");
    CHECK_GATE(parse_control_mode("inpaint", &parsed) && parsed == ControlMode::Inpaint, "Parse inpaint");

    // 4. Reject pruned AdaLN checkpoint
    ControlNetProbedSpec bad_spec{};
    std::string bad_err;
    const bool bad_ok = probe_controlnet_spec_from_file(
        (tmp_dir / "pruned_invalid.safetensors").string(), &bad_spec, 0, &bad_err);
    CHECK_GATE(!bad_ok, "Pruned 2-way AdaLN checkpoint must be rejected");

    std::cout << "[PASS] Dynamic safetensors header probing (4-blk BF16 + 5-blk sparse F32 + pruned rejection)\n";
    return true;
}

bool test_zero_init_after_proj_invariance(const fs::path& tmp_dir) {
    using namespace r9700::h3;

    H3ControlNetEngine engine;
    std::string err;
    CHECK_GATE(
        engine.load_from_file((tmp_dir / "zero_init_5blk.safetensors").string(), 50, &err),
        "load_from_file(zero_init_5blk) failed: " + err);

    const int64_t seq_len = 8;
    const int D = engine.spec().hidden_dim;
    const int P = engine.spec().patch_in_dim;
    const int C_cond = engine.spec().cond_dim;

    std::vector<float> main_hidden(static_cast<size_t>(seq_len * D));
    for (size_t i = 0; i < main_hidden.size(); ++i) {
        main_hidden[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.25f;
    }
    std::vector<float> temb(static_cast<size_t>(C_cond), 0.42f);

    ControlBranchCondition c1;
    c1.mode = ControlMode::Canny;
    c1.scale = 1.0f;
    c1.patch_tokens.assign(static_cast<size_t>(seq_len * P), 0.77f);

    ControlBranchCondition c2;
    c2.mode = ControlMode::Pose;
    c2.scale = 0.8f;
    c2.patch_tokens.assign(static_cast<size_t>(seq_len * P), -0.55f);

    ControlResidualTable residuals;
    CHECK_GATE(
        engine.forward_cpu(main_hidden, temb, seq_len, {c1, c2}, &residuals, 1.0f, &err),
        "forward_cpu(zero_init) failed: " + err);

    CHECK_GATE(residuals.block_residuals.size() == 5, "Expected 5 residual entries");
    CHECK_GATE(residuals.max_abs_value() == 0.0f, "Zero-init after_proj must yield exact zero residual");

    for (int target_blk : {0, 10, 20, 30, 40}) {
        CHECK_GATE(residuals.has_block(target_blk), "Expected mapped main block present");
        std::vector<float> main_copy = main_hidden;
        CHECK_GATE(residuals.inject_into(target_blk, main_copy, 1.0f), "inject_into failed");
        CHECK_GATE(l2_distance(main_copy, main_hidden) == 0.0,
                   "Zero-init after_proj injection must preserve main stream bit-identically");
    }
    CHECK_GATE(!residuals.has_block(5), "Unmapped main block 5 must not exist in residual table");

    std::cout << "[PASS] Zero-init after_proj zero-perturbation invariance (max_abs=0.0, L2_drift=0.0)\n";
    return true;
}

bool test_unpruned_adaln_all_six_paths(const fs::path& tmp_dir) {
    using namespace r9700::h3;

    H3ControlNetEngine base_engine;
    std::string err;
    CHECK_GATE(
        base_engine.load_from_file((tmp_dir / "oracle_cn_bf16.safetensors").string(), 0, &err),
        "load_from_file(oracle_cn_bf16) failed: " + err);

    const int64_t seq_len = 6;
    const int D = base_engine.spec().hidden_dim;
    const int P = base_engine.spec().patch_in_dim;
    const int C_cond = base_engine.spec().cond_dim;

    std::vector<float> temb(static_cast<size_t>(C_cond));
    for (size_t i = 0; i < temb.size(); ++i) {
        temb[i] = std::cos(static_cast<float>(i) * 0.21f) * 0.5f;
    }

    std::array<std::vector<float>, 6> mods;
    CHECK_GATE(base_engine.compute_unpruned_adaln(0, temb, &mods, &err),
               "compute_unpruned_adaln failed: " + err);
    for (int m = 0; m < 6; ++m) {
        CHECK_GATE(static_cast<int>(mods[static_cast<size_t>(m)].size()) == D,
                   "Each of the 6 AdaLN vectors must have length hidden_dim");
    }
    for (int m = 1; m < 6; ++m) {
        CHECK_GATE(l2_distance(mods[0], mods[static_cast<size_t>(m)]) > 1e-3,
                   "Unpruned 6-way AdaLN slices must be distinct");
    }

    std::vector<float> main_h(static_cast<size_t>(seq_len * D), 0.15f);
    for (size_t i = 0; i < main_h.size(); ++i) {
        main_h[i] = std::sin(static_cast<float>(i) * 0.19f) * 0.4f;
    }
    ControlBranchCondition cond;
    cond.mode = ControlMode::Depth;
    cond.scale = 0.9f;
    cond.patch_tokens.resize(static_cast<size_t>(seq_len * P));
    for (size_t i = 0; i < cond.patch_tokens.size(); ++i) {
        cond.patch_tokens[i] = std::cos(static_cast<float>(i) * 0.13f) * 0.3f;
    }

    ControlResidualTable base_res;
    CHECK_GATE(base_engine.forward_cpu(main_h, temb, seq_len, {cond}, &base_res, 1.0f, &err),
               "Base forward_cpu failed: " + err);
    const auto* base_blk0 = base_res.find(0);
    CHECK_GATE(base_blk0 != nullptr, "Expected residual at main block 0");

    // Perturb each of the 6 AdaLN slices independently via temb basis projection:
    // Verify all 6 unpruned modulation gates/scales/shifts actively affect block 0 residual.
    r9700::SafetensorsMmap raw_st;
    CHECK_GATE(raw_st.open((tmp_dir / "oracle_cn_bf16.safetensors").string(), &err),
               "Reopen safetensors failed");
    for (int slice = 0; slice < 6; ++slice) {
        H3ControlNetEngine mod_engine;
        CHECK_GATE(mod_engine.load_from_mmap(raw_st, 0, &err), "Reload engine failed");
        auto& blk0 = const_cast<std::vector<H3ControlBlockWeights>&>(mod_engine.blocks())[0];
        for (int d = 0; d < D; ++d) {
            blk0.scale_shift_table[static_cast<size_t>(slice * D + d)] += 0.35f;
        }
        ControlResidualTable pert_res;
        CHECK_GATE(mod_engine.forward_cpu(main_h, temb, seq_len, {cond}, &pert_res, 1.0f, &err),
                   "Perturbed AdaLN forward_cpu failed");
        const auto* pert_blk0 = pert_res.find(0);
        CHECK_GATE(pert_blk0 != nullptr, "Missing perturbed block 0 residual");
        const double diff = l2_distance(*base_blk0, *pert_blk0);
        CHECK_GATE(diff > 1e-3,
                   "AdaLN slice " + std::to_string(slice) + " had no effect (pruned path detected!)");
    }

    std::cout << "[PASS] Complete unpruned 6-way AdaLN numerical path verified (all 6 slices active)\n";
    return true;
}

bool test_vmm_1block_budget_planner() {
    using namespace r9700::h3;

    // Full-scale 25-block H3 Fun-ControlNet Union 2.0 overlaid on 50-block H3 DiT on 32GB R9700
    ControlNetProbedSpec full_spec{};
    full_spec.num_control_blocks = 25;
    full_spec.block_indices.resize(25);
    full_spec.injection_block_map.resize(25);
    for (int i = 0; i < 25; ++i) {
        full_spec.block_indices[static_cast<size_t>(i)] = i;
        full_spec.injection_block_map[static_cast<size_t>(i)] = i * 2;
    }
    full_spec.hidden_dim = 3072;
    full_spec.out_hidden_dim = 3072;
    full_spec.in_channels = 16;
    full_spec.patch_t = 1;
    full_spec.patch_h = 2;
    full_spec.patch_w = 2;
    full_spec.patch_in_dim = 64;
    full_spec.num_heads = 24;
    full_spec.head_dim = 128;
    full_spec.ffn_dim = 8192;
    full_spec.cond_dim = 3072;
    full_spec.has_union_embed = true;
    full_spec.has_before_proj = true;
    full_spec.has_qk_norm = true;
    full_spec.ffn_is_swiglu = true;
    full_spec.weight_elem_bytes = 2; // BF16

    VmmBudgetConfig cfg{};
    cfg.seq_len = 32760;
    cfg.total_vram_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.main_model_vram_bytes = 22ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.min_safety_headroom_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.prefetch_double_buffer = false;

    const Vmm1BlockBudgetPlan plan = plan_1block_vmm_budget(full_spec, cfg);

    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(3)
              << "[VMM 1-Block Plan] single_slot=" << (plan.single_block_slot_bytes / gib) << " GiB"
              << ", peak_cn=" << (plan.peak_controlnet_vram_bytes / gib) << " GiB"
              << ", naive_all=" << (plan.naive_all_blocks_vram_bytes / gib) << " GiB"
              << ", saved=" << (plan.saved_vram_bytes / gib) << " GiB"
              << ", safety_margin=" << (plan.safety_margin_after_peak_bytes / gib) << " GiB\n";

    CHECK_GATE(plan.fits_r9700_budget, "1-block VMM plan must fit 32GB R9700 with >=2GB safety margin");
    CHECK_GATE(plan.rotating_vmm_pool_bytes == plan.single_block_slot_bytes,
               "Strict 1-block mode must allocate exactly 1 block weight slot");
    CHECK_GATE(plan.saved_vram_bytes > 7ULL * 1024ULL * 1024ULL * 1024ULL,
               "25-block -> 1-block rotation must save > 7 GiB VRAM");
    CHECK_GATE(cfg.main_model_vram_bytes + plan.naive_all_blocks_vram_bytes > cfg.total_vram_bytes,
               "Naive 25-block resident weights would exceed 32 GiB R9700 budget");
    CHECK_GATE(plan.rotation_schedule.size() == 25, "Rotation schedule must cover all 25 blocks");
    CHECK_GATE(plan.rotation_schedule[0].evicted_control_block_idx == -1,
               "Step 0 has no prior block eviction");
    for (size_t i = 1; i < plan.rotation_schedule.size(); ++i) {
        CHECK_GATE(plan.rotation_schedule[i].vmm_slot_id == 0,
                   "Strict 1-block mode must reuse VMM slot 0");
        CHECK_GATE(plan.rotation_schedule[i].evicted_control_block_idx == static_cast<int>(i - 1),
                   "Step i must evict block i-1 before mapping block i");
        CHECK_GATE(plan.rotation_schedule[i].target_main_block_idx == static_cast<int>(i * 2),
                   "Target main DiT block mapping mismatch in schedule");
    }

    std::cout << "[PASS] 1-block VmmPool VRAM budget planner verified\n";
    return true;
}

bool test_pytorch_cpu_parity_and_multi_union_injection(const fs::path& tmp_dir) {
    using namespace r9700::h3;

    H3ControlNetEngine engine;
    std::string err;
    CHECK_GATE(
        engine.load_from_file((tmp_dir / "oracle_cn_bf16.safetensors").string(), 0, &err),
        "load_from_file(oracle_cn_bf16) failed: " + err);

    r9700::SafetensorsMmap io_st;
    CHECK_GATE(io_st.open((tmp_dir / "oracle_io.safetensors").string(), &err),
               "open(oracle_io.safetensors) failed: " + err);

    std::vector<float> main_hidden;
    std::vector<float> temb;
    std::vector<float> canny_cthw;
    std::vector<float> depth_tokens;
    std::vector<float> pose_cthw;
    std::vector<float> tile_tokens;
    std::vector<float> inpaint_cthw;
    std::vector<float> inpaint_mask;

    CHECK_GATE(read_f32_entry(io_st, "main_hidden", &main_hidden), "Read main_hidden");
    CHECK_GATE(read_f32_entry(io_st, "temb", &temb), "Read temb");
    CHECK_GATE(read_f32_entry(io_st, "canny_cthw", &canny_cthw), "Read canny_cthw");
    CHECK_GATE(read_f32_entry(io_st, "depth_tokens", &depth_tokens), "Read depth_tokens");
    CHECK_GATE(read_f32_entry(io_st, "pose_cthw", &pose_cthw), "Read pose_cthw");
    CHECK_GATE(read_f32_entry(io_st, "tile_tokens", &tile_tokens), "Read tile_tokens");
    CHECK_GATE(read_f32_entry(io_st, "inpaint_cthw", &inpaint_cthw), "Read inpaint_cthw");
    CHECK_GATE(read_f32_entry(io_st, "inpaint_mask", &inpaint_mask), "Read inpaint_mask");

    ControlBranchCondition b_canny;
    b_canny.mode = ControlMode::Canny;
    b_canny.scale = 0.85f;
    b_canny.spatial_cthw = std::move(canny_cthw);
    b_canny.t_dim = 2;
    b_canny.h_dim = 6;
    b_canny.w_dim = 4;

    ControlBranchCondition b_depth;
    b_depth.mode = ControlMode::Depth;
    b_depth.scale = 0.60f;
    b_depth.patch_tokens = std::move(depth_tokens);

    ControlBranchCondition b_pose;
    b_pose.mode = ControlMode::Pose;
    b_pose.scale = 0.45f;
    b_pose.spatial_cthw = std::move(pose_cthw);
    b_pose.t_dim = 2;
    b_pose.h_dim = 6;
    b_pose.w_dim = 4;

    ControlBranchCondition b_tile;
    b_tile.mode = ControlMode::Tile;
    b_tile.scale = 0.35f;
    b_tile.patch_tokens = std::move(tile_tokens);

    ControlBranchCondition b_inpaint;
    b_inpaint.mode = ControlMode::Inpaint;
    b_inpaint.scale = 0.75f;
    b_inpaint.spatial_cthw = std::move(inpaint_cthw);
    b_inpaint.t_dim = 2;
    b_inpaint.h_dim = 6;
    b_inpaint.w_dim = 4;
    b_inpaint.inpaint_mask = std::move(inpaint_mask);

    const int64_t seq_len = 12;
    const float global_scale = 0.90f;
    ControlResidualTable residuals;
    CHECK_GATE(
        engine.forward_cpu(
            main_hidden,
            temb,
            seq_len,
            {b_canny, b_depth, b_pose, b_tile, b_inpaint},
            &residuals,
            global_scale,
            &err),
        "forward_cpu(5-branch Union) failed: " + err);

    CHECK_GATE(residuals.block_residuals.size() == 4, "Expected 4 mapped residual blocks");

    double worst_cos = 1.0;
    double worst_rel_l2 = 0.0;

    for (int main_blk : {0, 4, 8, 12}) {
        CHECK_GATE(residuals.has_block(main_blk),
                   "Missing mapped main_block_idx " + std::to_string(main_blk));
        const std::vector<float>* got = residuals.find(main_blk);
        CHECK_GATE(got != nullptr, "Null residual vector");

        std::vector<float> ref;
        CHECK_GATE(read_f32_entry(io_st, "ref_res_block_" + std::to_string(main_blk), &ref),
                   "Missing PyTorch reference residual");

        const ParityMetrics pm = compute_parity(*got, ref);
        worst_cos = std::min(worst_cos, pm.cos_sim);
        worst_rel_l2 = std::max(worst_rel_l2, pm.rel_l2);

        std::cout << std::scientific << std::setprecision(6)
                  << "  [Block " << std::setw(2) << main_blk << " Parity] "
                  << "cos=" << std::fixed << std::setprecision(8) << pm.cos_sim
                  << ", relL2=" << std::scientific << std::setprecision(4) << pm.rel_l2
                  << ", max_abs=" << pm.max_abs << "\n";

        CHECK_GATE(pm.cos_sim > 0.999, "Block cosine similarity failed CHECK_GATE (> 0.999)");
        CHECK_GATE(pm.rel_l2 < 1e-3, "Block relL2 failed CHECK_GATE (< 1e-3)");

        // Verify residual injection into a simulated main DiT hidden state [seq_len, out_hidden_dim=96]
        std::vector<float> sim_main(got->size(), 0.25f);
        CHECK_GATE(residuals.inject_into(main_blk, sim_main, 1.0f), "inject_into failed");
        std::vector<float> expected_injected(ref.size());
        for (size_t k = 0; k < ref.size(); ++k) {
            expected_injected[k] = 0.25f + ref[k];
        }
        const ParityMetrics inj_pm = compute_parity(sim_main, expected_injected);
        CHECK_GATE(inj_pm.cos_sim > 0.999 && inj_pm.rel_l2 < 1e-3,
                   "Injected main DiT stream parity failed CHECK_GATE");
    }

    // Non-targeted main DiT blocks must remain untouched
    for (int untouched_blk : {1, 2, 3, 5, 11}) {
        std::vector<float> untouched(static_cast<size_t>(seq_len * 96), 1.0f);
        CHECK_GATE(!residuals.inject_into(untouched_blk, untouched, 1.0f),
                   "Non-mapped main block should return false on inject_into");
        CHECK_GATE(untouched[0] == 1.0f, "Non-mapped main block must remain untouched");
    }

    std::cout << std::fixed << std::setprecision(8)
              << "[PASS] PyTorch CPU 5-Branch Union Parity Summary: min_cos=" << worst_cos
              << ", max_relL2=" << std::scientific << std::setprecision(4) << worst_rel_l2 << "\n";
    return true;
}

} // namespace

int main() {
    const fs::path tmp_dir = "build_tier2_cn/tmp_cn_oracle";
    bool all_ok = false;
    {
        ScopedTempDir guard(tmp_dir);
        if (generate_pytorch_oracle_artifacts(tmp_dir) &&
            test_dynamic_probing(tmp_dir) &&
            test_zero_init_after_proj_invariance(tmp_dir) &&
            test_unpruned_adaln_all_six_paths(tmp_dir) &&
            test_vmm_1block_budget_planner() &&
            test_pytorch_cpu_parity_and_multi_union_injection(tmp_dir)) {
            all_ok = true;
        }
    }

    std::error_code ec;
    if (fs::exists(tmp_dir, ec)) {
        std::cerr << "[GATE FAIL] Temporary synthetic directory was not cleaned up!\n";
        return 1;
    }
    std::cout << "[CLEANUP] Verified temporary synthetic test files deleted (0 bytes remaining).\n";

    if (!all_ok) {
        return 1;
    }
    std::cout << "[ALL GATES PASSED] P2_CONTROLNET_PREP_v2 CPU verification succeeded (rc=0).\n";
    return 0;
}
