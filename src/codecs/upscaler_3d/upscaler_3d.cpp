#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <sstream>

namespace r9700::upscaler_3d {

const std::array<float, 24>& default_latents_mean() {
    static const std::array<float, 24> kMean = {
        0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
        -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
        -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
        -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
        -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
        -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
    };
    return kMean;
}

const std::array<float, 24>& default_latents_std() {
    static const std::array<float, 24> kStd = {
        1.2223774194717407f, 1.2767263650894165f, 1.68317747116088865f, 1.7549455165863037f,
        1.5636216402053833f, 2.194143533706665f, 0.96531379222869875f, 1.05698859691619875f,
        0.841948926448822f, 0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
        0.7996809482574463f, 0.44988900423049925f, 0.7197399735450745f, 0.69362932443618775f,
        2.961095094680786f, 2.7694199085235595f, 3.0496184825897215f, 2.1088054180145265f,
        3.276226282119751f, 3.1627357006073f, 2.28168129920959475f, 2.6127843856811525f,
    };
    return kStd;
}

std::vector<TemporalSlab> build_temporal_slabs(int32_t total_t, int32_t halo, int32_t slab_frames) {
    std::vector<TemporalSlab> out;
    if (total_t <= 0 || slab_frames <= 0) {
        return out;
    }
    for (int32_t t0 = 0; t0 < total_t; t0 += slab_frames) {
        int32_t t1 = std::min(t0 + slab_frames, total_t);
        int32_t a = std::max(t0 - halo, 0);
        int32_t b = std::min(t1 + halo, total_t);
        out.push_back(TemporalSlab{t0, t1, a, b});
    }
    return out;
}

L3Conv3dTilePlan plan_l3_conv3d_tiling(
    int32_t t_slab,
    int32_t height,
    int32_t width,
    int32_t in_channels,
    int32_t out_channels,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    size_t max_col_bytes,
    size_t max_acc_bytes)
{
    L3Conv3dTilePlan plan;
    if (t_slab <= 0 || height <= 0 || width <= 0 || in_channels <= 0 || out_channels <= 0 ||
        k_t <= 0 || k_h <= 0 || k_w <= 0) {
        return plan;
    }
    int64_t m_total = static_cast<int64_t>(t_slab) * height * width;
    int64_t k_dim = static_cast<int64_t>(in_channels) * k_t * k_h * k_w;
    plan.total_tokens = static_cast<int32_t>(m_total);
    plan.k_dim = static_cast<int32_t>(k_dim);
    plan.out_channels = out_channels;
    plan.weight_bytes = static_cast<size_t>(out_channels) * static_cast<size_t>(k_dim) * sizeof(__hip_bfloat16);

    size_t bytes_per_col_row = static_cast<size_t>(k_dim) * sizeof(__hip_bfloat16);
    size_t bytes_per_acc_row = static_cast<size_t>(out_channels) * sizeof(float);

    size_t max_rows_col = bytes_per_col_row > 0 ? (max_col_bytes / bytes_per_col_row) : 1;
    size_t max_rows_acc = bytes_per_acc_row > 0 ? (max_acc_bytes / bytes_per_acc_row) : 1;
    size_t max_rows = std::min(max_rows_col, max_rows_acc);

    // Align tile_tokens down to multiple of 64 (Wave32 WMMA M-tile friendly) when >= 64.
    if (max_rows >= 64) {
        max_rows = (max_rows / 64) * 64;
    }
    if (max_rows == 0) {
        max_rows = 1;
    }

    int32_t tile_m = static_cast<int32_t>(std::min<int64_t>(m_total, static_cast<int64_t>(max_rows)));
    plan.tile_tokens = tile_m;
    plan.num_tiles = static_cast<int32_t>((m_total + tile_m - 1) / tile_m);
    plan.col_tile_bytes = static_cast<size_t>(tile_m) * bytes_per_col_row;
    plan.acc_tile_bytes = static_cast<size_t>(tile_m) * bytes_per_acc_row;
    return plan;
}

namespace {

inline size_t align_up_bytes(size_t bytes, size_t align) {
    if (align <= 1) return bytes;
    return ((bytes + align - 1) / align) * align;
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

bool bind_conv3d(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    int32_t groups,
    Conv3dHostView& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    if (!mmap.has(wk)) {
        if (err) *err = "Missing conv3d weight: " + wk;
        return false;
    }
    const auto& we = mmap.at(wk);
    if (we.dtype != DType::BF16 || we.shape.size() != 5) {
        if (err) *err = "Invalid conv3d weight dtype/ndim for: " + wk;
        return false;
    }
    consumed.insert(wk);

    out.weight = static_cast<const __hip_bfloat16*>(we.host_ptr);
    out.out_channels = static_cast<int32_t>(we.shape[0]);
    out.groups = groups;
    out.in_channels = static_cast<int32_t>(we.shape[1]) * groups;
    out.k_t = static_cast<int32_t>(we.shape[2]);
    out.k_h = static_cast<int32_t>(we.shape[3]);
    out.k_w = static_cast<int32_t>(we.shape[4]);
    out.pad_t = out.k_t / 2;
    out.pad_h = out.k_h / 2;
    out.pad_w = out.k_w / 2;

    if (mmap.has(bk)) {
        const auto& be = mmap.at(bk);
        if (be.dtype != DType::BF16 || be.shape.size() != 1 || be.shape[0] != we.shape[0]) {
            if (err) *err = "Invalid conv3d bias for: " + bk;
            return false;
        }
        out.bias = static_cast<const __hip_bfloat16*>(be.host_ptr);
        consumed.insert(bk);
    } else {
        out.bias = nullptr;
    }
    return true;
}

bool bind_group_norm(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    int32_t num_groups,
    float eps,
    GroupNormHostView& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    if (!mmap.has(wk) || !mmap.has(bk)) {
        if (err) *err = "Missing GroupNorm weight/bias: " + prefix;
        return false;
    }
    const auto& we = mmap.at(wk);
    const auto& be = mmap.at(bk);
    if (we.dtype != DType::BF16 || be.dtype != DType::BF16 ||
        we.shape.size() != 1 || be.shape.size() != 1 || we.shape[0] != be.shape[0]) {
        if (err) *err = "Invalid GroupNorm shape/dtype: " + prefix;
        return false;
    }
    consumed.insert(wk);
    consumed.insert(bk);
    out.weight = static_cast<const __hip_bfloat16*>(we.host_ptr);
    out.bias = static_cast<const __hip_bfloat16*>(be.host_ptr);
    out.channels = static_cast<int32_t>(we.shape[0]);
    out.num_groups = num_groups;
    out.eps = eps;
    return true;
}

bool bind_linear(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    LinearHostView& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    if (!mmap.has(wk)) {
        if (err) *err = "Missing linear weight: " + wk;
        return false;
    }
    const auto& we = mmap.at(wk);
    if (we.dtype != DType::BF16 || we.shape.size() != 2) {
        if (err) *err = "Invalid linear weight shape/dtype: " + wk;
        return false;
    }
    consumed.insert(wk);
    out.weight = static_cast<const __hip_bfloat16*>(we.host_ptr);
    out.out_features = static_cast<int32_t>(we.shape[0]);
    out.in_features = static_cast<int32_t>(we.shape[1]);
    if (mmap.has(bk)) {
        const auto& be = mmap.at(bk);
        if (be.dtype != DType::BF16 || be.shape.size() != 1 || be.shape[0] != we.shape[0]) {
            if (err) *err = "Invalid linear bias: " + bk;
            return false;
        }
        out.bias = static_cast<const __hip_bfloat16*>(be.host_ptr);
        consumed.insert(bk);
    } else {
        out.bias = nullptr;
    }
    return true;
}

bool probe_block_list(
    const SafetensorsMmap& mmap,
    const std::string& list_name,
    int32_t num_groups,
    float eps,
    std::vector<UpscalerStageSlot>& schedule,
    std::vector<ResBlockEmb3DDesc>& res_blocks,
    std::vector<TemporalConvDesc>& temp_blocks,
    int32_t& detected_temporal_kernel,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string prefix = list_name + ".";
    std::set<int32_t> indices;
    for (const auto& k : mmap.keys()) {
        if (k.rfind(prefix, 0) == 0) {
            size_t dot = k.find('.', prefix.size());
            if (dot != std::string::npos) {
                int32_t idx = std::stoi(k.substr(prefix.size(), dot - prefix.size()));
                indices.insert(idx);
            }
        }
    }

    schedule.clear();
    res_blocks.clear();
    temp_blocks.clear();

    for (int32_t idx : indices) {
        std::string bpref = prefix + std::to_string(idx);
        if (mmap.has(bpref + ".emb_layers.1.weight")) {
            ResBlockEmb3DDesc rb;
            rb.module_index = idx;
            if (!bind_group_norm(mmap, bpref + ".in_layers.0", num_groups, eps, rb.in_norm, consumed, err)) return false;
            if (!bind_conv3d(mmap, bpref + ".in_layers.2", 1, rb.in_conv, consumed, err)) return false;
            if (!bind_linear(mmap, bpref + ".emb_layers.1", rb.emb_proj, consumed, err)) return false;
            if (!bind_group_norm(mmap, bpref + ".out_norm", num_groups, eps, rb.out_norm, consumed, err)) return false;
            if (!bind_conv3d(mmap, bpref + ".out_layers.2", 1, rb.out_conv, consumed, err)) return false;
            int32_t sub = static_cast<int32_t>(res_blocks.size());
            res_blocks.push_back(rb);
            schedule.push_back(UpscalerStageSlot{UpscalerBlockKind::ResBlockEmb3D, sub});
        } else if (mmap.has(bpref + ".dwconv.weight")) {
            TemporalConvDesc tc;
            tc.module_index = idx;
            if (!bind_group_norm(mmap, bpref + ".norm", num_groups, eps, tc.norm, consumed, err)) return false;
            int32_t ch = tc.norm.channels;
            if (!bind_conv3d(mmap, bpref + ".dwconv", ch, tc.dwconv, consumed, err)) return false;
            if (!bind_conv3d(mmap, bpref + ".pwconv", 1, tc.pwconv, consumed, err)) return false;
            if (detected_temporal_kernel == 0) {
                detected_temporal_kernel = tc.dwconv.k_t;
            }
            int32_t sub = static_cast<int32_t>(temp_blocks.size());
            temp_blocks.push_back(tc);
            schedule.push_back(UpscalerStageSlot{UpscalerBlockKind::TemporalConv, sub});
        } else {
            if (err) *err = "Unrecognized block structure at " + bpref;
            return false;
        }
    }
    return true;
}

} // namespace

LatentUpscaler3D::~LatentUpscaler3D() {
    if (gpu_ && gpu_deleter_) {
        gpu_deleter_(gpu_);
    }
    gpu_ = nullptr;
    gpu_deleter_ = nullptr;
}

bool LatentUpscaler3D::load_and_probe(const std::string& safetensors_path, std::string* err) {
    if (!mmap_.open(safetensors_path, err)) {
        return false;
    }

    std::set<std::string> consumed;
    cfg_ = Upscaler3DConfig{};
    cfg_.num_groups = 32;
    cfg_.slab_frames = 16;
    cfg_.norm_eps = 1e-5f;

    if (!bind_conv3d(mmap_, "conv_in", 1, conv_in_, consumed, err)) return false;
    if (!bind_linear(mmap_, "embed.0", embed_0_, consumed, err)) return false;
    if (!bind_linear(mmap_, "embed.2", embed_2_, consumed, err)) return false;
    if (!bind_group_norm(mmap_, "norm_out", cfg_.num_groups, cfg_.norm_eps, norm_out_, consumed, err)) return false;
    if (!bind_conv3d(mmap_, "conv_out", 1, conv_out_, consumed, err)) return false;

    int32_t temp_k = 0;
    if (!probe_block_list(mmap_, "in_blocks", cfg_.num_groups, cfg_.norm_eps,
                          in_schedule_, in_res_, in_temp_, temp_k, consumed, err)) {
        return false;
    }
    if (!probe_block_list(mmap_, "out_blocks", cfg_.num_groups, cfg_.norm_eps,
                          out_schedule_, out_res_, out_temp_, temp_k, consumed, err)) {
        return false;
    }

    cfg_.in_channels = conv_in_.in_channels;
    cfg_.out_channels = conv_out_.out_channels;
    cfg_.model_channels = conv_in_.out_channels;
    cfg_.emb_channels = embed_2_.out_features;
    cfg_.in_res_blocks = static_cast<int32_t>(in_res_.size());
    cfg_.in_temporal_blocks = static_cast<int32_t>(in_temp_.size());
    cfg_.out_res_blocks = static_cast<int32_t>(out_res_.size());
    cfg_.out_temporal_blocks = static_cast<int32_t>(out_temp_.size());
    cfg_.temporal_kernel = temp_k;

    const auto all_keys = mmap_.keys();
    cfg_.total_tensors = all_keys.size();
    cfg_.mapped_tensors = consumed.size();
    cfg_.total_weight_bytes = 0;
    unmapped_keys_.clear();
    for (const auto& k : all_keys) {
        cfg_.total_weight_bytes += mmap_.at(k).nbytes();
        if (consumed.find(k) == consumed.end()) {
            unmapped_keys_.push_back(k);
        }
    }

    latents_mean_.assign(default_latents_mean().begin(), default_latents_mean().end());
    latents_std_.assign(default_latents_std().begin(), default_latents_std().end());

    if (!unmapped_keys_.empty()) {
        if (err) {
            *err = "Unmapped tensors in 3D upscaler (" + std::to_string(unmapped_keys_.size()) +
                   "), first: " + unmapped_keys_[0];
        }
        return false;
    }
    return true;
}

void LatentUpscaler3D::set_latent_stats(const std::vector<float>& mean, const std::vector<float>& std_dev) {
    latents_mean_ = mean;
    latents_std_ = std_dev;
}

size_t LatentUpscaler3D::max_conv_weight_bytes() const noexcept {
    size_t max_b = 0;
    auto check_conv = [&](const Conv3dHostView& c) {
        const size_t n = static_cast<size_t>(c.out_channels) * static_cast<size_t>(c.in_channels) *
                         static_cast<size_t>(c.k_t) * static_cast<size_t>(c.k_h) * static_cast<size_t>(c.k_w);
        max_b = std::max(max_b, n * sizeof(__hip_bfloat16));
    };
    check_conv(conv_in_);
    check_conv(conv_out_);
    for (const auto& r : in_res_) {
        check_conv(r.in_conv);
        check_conv(r.out_conv);
    }
    for (const auto& t : in_temp_) {
        check_conv(t.pwconv);
    }
    for (const auto& r : out_res_) {
        check_conv(r.in_conv);
        check_conv(r.out_conv);
    }
    for (const auto& t : out_temp_) {
        check_conv(t.pwconv);
    }
    if (max_b == 0) {
        const size_t ch = static_cast<size_t>(cfg_.model_channels > 0 ? cfg_.model_channels : 512);
        max_b = ch * ch * 27ULL * sizeof(__hip_bfloat16);
    }
    return align_up_bytes(max_b, 256);
}

UpscalerVramBudget LatentUpscaler3D::estimate_vram_budget(
    int32_t batch,
    int32_t latent_t,
    int32_t in_h,
    int32_t in_w,
    int32_t out_h,
    int32_t out_w) const
{
    UpscalerVramBudget b{};
    const int32_t ch = cfg_.model_channels > 0 ? cfg_.model_channels : 512;
    const int32_t max_hw = std::max(in_h * in_w, out_h * out_w);
    const int32_t halo = std::max(1, cfg_.temporal_kernel / 2);
    const int32_t max_slab_t = std::min(latent_t, cfg_.slab_frames + 2 * halo);

    // Repacked BF16 weights + norms + biases (aligned per tensor).
    b.weights_bytes = align_up_bytes(cfg_.total_weight_bytes + (4ULL << 20), 256);

    // Two clip-sized NDHWC BF16 feature buffers (x and h) at max spatial size:
    // 2 * B * T * max(H*W) * C * 2 bytes. For [1, 31, 68, 120, 512]: ~0.98 GiB.
    size_t one_clip_act = static_cast<size_t>(batch) * latent_t * max_hw * ch * sizeof(__hip_bfloat16);
    b.persistent_act_bytes = 2ULL * align_up_bytes(one_clip_act, 256) +
                             2ULL * align_up_bytes(static_cast<size_t>(batch) * cfg_.in_channels * latent_t * max_hw * sizeof(float), 256);

    // Slab temporary buffer (norm_silu output + conv slab output): 2 * B * max_slab_t * max_hw * C * 2 bytes.
    size_t one_slab = static_cast<size_t>(batch) * max_slab_t * max_hw * ch * sizeof(__hip_bfloat16);
    b.slab_scratch_bytes = 2ULL * align_up_bytes(one_slab, 256) + (2ULL << 20);

    // L3-resident im2col + Conv3D weight repack staging buffer (strictly <= 36 MiB).
    L3Conv3dTilePlan plan = plan_l3_conv3d_tiling(
        max_slab_t,
        std::max(in_h, out_h),
        std::max(in_w, out_w),
        ch,
        ch,
        3, 3, 3);
    b.l3_im2col_col_bytes = align_up_bytes(std::max(plan.col_tile_bytes, max_conv_weight_bytes()), 256);
    b.l3_im2col_acc_bytes = 0;
    b.blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;

    b.total_stage_bytes = b.weights_bytes +
                          b.persistent_act_bytes +
                          b.slab_scratch_bytes +
                          b.l3_im2col_col_bytes +
                          b.blas_workspace_bytes;
    b.vmm_aligned_bytes = align_up_bytes(b.total_stage_bytes, VmmPool::kDefaultGranularity);
    return b;
}

// --- Pure CPU Reference Math ---

void cpu_clip_group_norm_stats(
    const float* x_ncthw,
    int32_t batch,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t num_groups,
    float eps,
    float* out_mean,
    float* out_rstd)
{
    int32_t c_per_g = channels / num_groups;
    int64_t thw = static_cast<int64_t>(t) * h * w;
    double inv_n = 1.0 / static_cast<double>(static_cast<int64_t>(c_per_g) * thw);

    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t g = 0; g < num_groups; ++g) {
            double sum = 0.0;
            double sq_sum = 0.0;
            for (int32_t ci = 0; ci < c_per_g; ++ci) {
                int32_t c = g * c_per_g + ci;
                const float* ptr = x_ncthw + (static_cast<int64_t>(b) * channels + c) * thw;
                for (int64_t idx = 0; idx < thw; ++idx) {
                    double v = static_cast<double>(ptr[idx]);
                    sum += v;
                    sq_sum += v * v;
                }
            }
            double mean = sum * inv_n;
            double var = std::max(0.0, sq_sum * inv_n - mean * mean);
            int32_t bg = b * num_groups + g;
            out_mean[bg] = static_cast<float>(mean);
            out_rstd[bg] = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
        }
    }
}

void cpu_fused_group_norm_mod_silu_ndhwc(
    const float* x_ncthw_slab,
    const float* norm_weight,
    const float* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const float* mod_scale,
    const float* mod_shift,
    float* out_ndhwc,
    int32_t batch,
    int32_t channels,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t num_groups)
{
    int32_t c_per_g = channels / num_groups;
    int64_t thw = static_cast<int64_t>(t_slab) * h * w;
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t ti = 0; ti < t_slab; ++ti) {
            for (int32_t hi = 0; hi < h; ++hi) {
                for (int32_t wi = 0; wi < w; ++wi) {
                    int64_t sp = (static_cast<int64_t>(ti) * h + hi) * w + wi;
                    float* dst = out_ndhwc + (static_cast<int64_t>(b) * thw + sp) * channels;
                    for (int32_t c = 0; c < channels; ++c) {
                        int32_t g = c / c_per_g;
                        float m = clip_mean[b * num_groups + g];
                        float r = clip_rstd[b * num_groups + g];
                        float x = x_ncthw_slab[(static_cast<int64_t>(b) * channels + c) * thw + sp];
                        float gn = (x - m) * r;
                        float s = mod_scale ? (1.0f + mod_scale[c]) : 1.0f;
                        float sh = mod_shift ? mod_shift[c] : 0.0f;
                        float w_eff = norm_weight[c] * s;
                        float b_eff = norm_bias[c] * s + sh;
                        dst[c] = silu_f32(gn * w_eff + b_eff);
                    }
                }
            }
        }
    }
}

void cpu_im2col3d_ndhwc_tile(
    const float* in_ndhwc,
    float* col_out,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w,
    int32_t row_start,
    int32_t num_rows)
{
    int64_t hw = static_cast<int64_t>(h) * w;
    int64_t k_dim = static_cast<int64_t>(c_in) * k_t * k_h * k_w;
    // Weight layout from PyTorch Conv3d is [C_out, C_in, kT, kH, kW] row-major.
    // Matching K-axis order: ((ci * kT + dt) * kH + dh) * kW + dw.
    for (int32_t r = 0; r < num_rows; ++r) {
        int64_t global_row = static_cast<int64_t>(row_start) + r;
        int32_t to = static_cast<int32_t>(global_row / hw);
        int32_t rem = static_cast<int32_t>(global_row % hw);
        int32_t ho = rem / w;
        int32_t wo = rem % w;
        float* dst_row = col_out + static_cast<int64_t>(r) * k_dim;

        for (int32_t dt = 0; dt < k_t; ++dt) {
            int32_t ti = to + dt - pad_t;
            for (int32_t dh = 0; dh < k_h; ++dh) {
                int32_t hi = ho + dh - pad_h;
                for (int32_t dw = 0; dw < k_w; ++dw) {
                    int32_t wi = wo + dw - pad_w;
                    bool valid = (ti >= 0 && ti < t_slab && hi >= 0 && hi < h && wi >= 0 && wi < w);
                    int32_t k_sub = (dt * k_h + dh) * k_w + dw;
                    int32_t k_spatial = k_t * k_h * k_w;
                    if (valid) {
                        const float* src = in_ndhwc + ((static_cast<int64_t>(ti) * h + hi) * w + wi) * c_in;
                        for (int32_t ci = 0; ci < c_in; ++ci) {
                            dst_row[static_cast<int64_t>(ci) * k_spatial + k_sub] = src[ci];
                        }
                    } else {
                        for (int32_t ci = 0; ci < c_in; ++ci) {
                            dst_row[static_cast<int64_t>(ci) * k_spatial + k_sub] = 0.0f;
                        }
                    }
                }
            }
        }
    }
}

void cpu_conv3d_l3_tiled_ref(
    const float* in_ndhwc,
    const float* weight_oikdhw,
    const float* bias,
    float* out_ndhwc,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t c_in,
    int32_t c_out,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w,
    size_t max_col_bytes,
    size_t max_acc_bytes)
{
    L3Conv3dTilePlan plan = plan_l3_conv3d_tiling(
        t_slab, h, w, c_in, c_out, k_t, k_h, k_w, max_col_bytes, max_acc_bytes);
    std::vector<float> col(static_cast<size_t>(plan.tile_tokens) * plan.k_dim);

    for (int32_t row0 = 0; row0 < plan.total_tokens; row0 += plan.tile_tokens) {
        int32_t m_cur = std::min(plan.tile_tokens, plan.total_tokens - row0);
        cpu_im2col3d_ndhwc_tile(
            in_ndhwc, col.data(), t_slab, h, w, c_in,
            k_t, k_h, k_w, pad_t, pad_h, pad_w, row0, m_cur);

        for (int32_t m = 0; m < m_cur; ++m) {
            const float* col_row = col.data() + static_cast<int64_t>(m) * plan.k_dim;
            float* dst = out_ndhwc + static_cast<int64_t>(row0 + m) * c_out;
            for (int32_t co = 0; co < c_out; ++co) {
                const float* w_row = weight_oikdhw + static_cast<int64_t>(co) * plan.k_dim;
                double acc = bias ? static_cast<double>(bias[co]) : 0.0;
                for (int32_t k = 0; k < plan.k_dim; ++k) {
                    acc += static_cast<double>(col_row[k]) * static_cast<double>(w_row[k]);
                }
                dst[co] = static_cast<float>(acc);
            }
        }
    }
}

void cpu_conv3d_naive_ncthw(
    const float* in_ncthw,
    const float* weight_oikdhw,
    const float* bias,
    float* out_ncthw,
    int32_t batch,
    int32_t c_in,
    int32_t c_out,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t co = 0; co < c_out; ++co) {
            for (int32_t to = 0; to < t; ++to) {
                for (int32_t ho = 0; ho < h; ++ho) {
                    for (int32_t wo = 0; wo < w; ++wo) {
                        double acc = bias ? static_cast<double>(bias[co]) : 0.0;
                        for (int32_t ci = 0; ci < c_in; ++ci) {
                            for (int32_t dt = 0; dt < k_t; ++dt) {
                                int32_t ti = to + dt - pad_t;
                                if (ti < 0 || ti >= t) continue;
                                for (int32_t dh = 0; dh < k_h; ++dh) {
                                    int32_t hi = ho + dh - pad_h;
                                    if (hi < 0 || hi >= h) continue;
                                    for (int32_t dw = 0; dw < k_w; ++dw) {
                                        int32_t wi = wo + dw - pad_w;
                                        if (wi < 0 || wi >= w) continue;
                                        int64_t in_idx = (static_cast<int64_t>(b) * c_in + ci) * thw +
                                                         (static_cast<int64_t>(ti) * h + hi) * w + wi;
                                        int64_t w_idx = (((static_cast<int64_t>(co) * c_in + ci) * k_t + dt) * k_h + dh) * k_w + dw;
                                        acc += static_cast<double>(in_ncthw[in_idx]) * static_cast<double>(weight_oikdhw[w_idx]);
                                    }
                                }
                            }
                        }
                        out_ncthw[(static_cast<int64_t>(b) * c_out + co) * thw + (static_cast<int64_t>(to) * h + ho) * w + wo] =
                            static_cast<float>(acc);
                    }
                }
            }
        }
    }
}

void cpu_trilinear_upsample3d_ndhwc(
    const float* in_ndhwc,
    float* out_ndhwc,
    int32_t batch,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t out_t,
    int32_t out_h,
    int32_t out_w,
    int32_t channels)
{
    auto coord_weight = [](int32_t out_i, int32_t in_len, int32_t out_len, int32_t& i0, int32_t& i1, float& lam) {
        if (out_len == in_len || in_len == 1) {
            i0 = std::min(out_i, in_len - 1);
            i1 = i0;
            lam = 0.0f;
            return;
        }
        float scale = static_cast<float>(in_len) / static_cast<float>(out_len);
        float src = (static_cast<float>(out_i) + 0.5f) * scale - 0.5f;
        if (src <= 0.0f) {
            i0 = 0;
            i1 = 0;
            lam = 0.0f;
        } else if (src >= static_cast<float>(in_len - 1)) {
            i0 = in_len - 1;
            i1 = in_len - 1;
            lam = 0.0f;
        } else {
            i0 = static_cast<int32_t>(std::floor(src));
            i1 = i0 + 1;
            lam = src - static_cast<float>(i0);
        }
    };

    int64_t in_thw = static_cast<int64_t>(in_t) * in_h * in_w;
    int64_t out_thw = static_cast<int64_t>(out_t) * out_h * out_w;
    for (int32_t b = 0; b < batch; ++b) {
        const float* b_in = in_ndhwc + static_cast<int64_t>(b) * in_thw * channels;
        float* b_out = out_ndhwc + static_cast<int64_t>(b) * out_thw * channels;
        for (int32_t ot = 0; ot < out_t; ++ot) {
            int32_t t0, t1;
            float wt;
            coord_weight(ot, in_t, out_t, t0, t1, wt);
            for (int32_t oh = 0; oh < out_h; ++oh) {
                int32_t h0, h1;
                float wh;
                coord_weight(oh, in_h, out_h, h0, h1, wh);
                for (int32_t ow = 0; ow < out_w; ++ow) {
                    int32_t w0, w1;
                    float ww;
                    coord_weight(ow, in_w, out_w, w0, w1, ww);

                    const float* p000 = b_in + ((static_cast<int64_t>(t0) * in_h + h0) * in_w + w0) * channels;
                    const float* p001 = b_in + ((static_cast<int64_t>(t0) * in_h + h0) * in_w + w1) * channels;
                    const float* p010 = b_in + ((static_cast<int64_t>(t0) * in_h + h1) * in_w + w0) * channels;
                    const float* p011 = b_in + ((static_cast<int64_t>(t0) * in_h + h1) * in_w + w1) * channels;
                    const float* p100 = b_in + ((static_cast<int64_t>(t1) * in_h + h0) * in_w + w0) * channels;
                    const float* p101 = b_in + ((static_cast<int64_t>(t1) * in_h + h0) * in_w + w1) * channels;
                    const float* p110 = b_in + ((static_cast<int64_t>(t1) * in_h + h1) * in_w + w0) * channels;
                    const float* p111 = b_in + ((static_cast<int64_t>(t1) * in_h + h1) * in_w + w1) * channels;

                    float* dst = b_out + ((static_cast<int64_t>(ot) * out_h + oh) * out_w + ow) * channels;
                    float wt0 = 1.0f - wt, wt1 = wt;
                    float wh0 = 1.0f - wh, wh1 = wh;
                    float ww0 = 1.0f - ww, ww1 = ww;
                    for (int32_t c = 0; c < channels; ++c) {
                        float c00 = p000[c] * ww0 + p001[c] * ww1;
                        float c01 = p010[c] * ww0 + p011[c] * ww1;
                        float c10 = p100[c] * ww0 + p101[c] * ww1;
                        float c11 = p110[c] * ww0 + p111[c] * ww1;
                        float c0 = c00 * wh0 + c01 * wh1;
                        float c1 = c10 * wh0 + c11 * wh1;
                        dst[c] = c0 * wt0 + c1 * wt1;
                    }
                }
            }
        }
    }
}

void cpu_pixel_shuffle_2x_ndhwc(
    const float* in_ndhwc,
    float* out_ndhwc,
    int32_t batch,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t out_channels)
{
    int32_t in_channels = out_channels * 4;
    int32_t out_h = h * 2;
    int32_t out_w = w * 2;
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t ti = 0; ti < t; ++ti) {
            for (int32_t hi = 0; hi < h; ++hi) {
                for (int32_t wi = 0; wi < w; ++wi) {
                    const float* src = in_ndhwc + (((static_cast<int64_t>(b) * t + ti) * h + hi) * w + wi) * in_channels;
                    for (int32_t sub_y = 0; sub_y < 2; ++sub_y) {
                        for (int32_t sub_x = 0; sub_x < 2; ++sub_x) {
                            int32_t sub = sub_y * 2 + sub_x;
                            float* dst = out_ndhwc +
                                (((static_cast<int64_t>(b) * t + ti) * out_h + (hi * 2 + sub_y)) * out_w + (wi * 2 + sub_x)) * out_channels;
                            for (int32_t c = 0; c < out_channels; ++c) {
                                dst[c] = src[c * 4 + sub];
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace r9700::upscaler_3d
