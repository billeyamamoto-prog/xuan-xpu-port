#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace r9700::upscaler_3d {
namespace {

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool check_hip(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) return true;
    if (err) {
        const char* msg = hipGetErrorString(st);
        *err = std::string(what) + ": " + (msg ? msg : "hipError");
    }
    return false;
}

struct DevConv3d {
    __hip_bfloat16 *w_ok = nullptr, *bias = nullptr;
    int32_t c_in = 0, c_out = 0, k_t = 1, k_h = 1, k_w = 1, pad_t = 0, pad_h = 0, pad_w = 0;
};

struct DevGroupNorm {
    __hip_bfloat16 *weight = nullptr, *bias = nullptr;
    int32_t channels = 0, num_groups = 32;
    float eps = 1e-5f;
};

struct DevResBlock {
    DevGroupNorm in_norm{}, out_norm{};
    DevConv3d in_conv{}, out_conv{};
    int32_t mod_slot = 0;
};

struct DevTempBlock {
    DevGroupNorm norm{};
    __hip_bfloat16 *dw_weight = nullptr, *dw_bias = nullptr;
    int32_t dw_kt = 1;
    DevConv3d pw_conv{};
};

struct StageProfile {
    bool enabled = false;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    double im2col_ms = 0.0, gemm3d_ms = 0.0, gemm1x1_ms = 0.0;
    double gn_stats_ms = 0.0, gn_silu_ms = 0.0, dwconv_ms = 0.0, res_add_ms = 0.0, trilinear_ms = 0.0, io_norm_ms = 0.0;
    int32_t gemm3d_calls = 0, gemm1x1_calls = 0;
    void init() {
        const char* env = std::getenv("R9700_UPSCALER_PROFILE");
        enabled = (env && env[0] == '1');
        if (enabled) { (void)hipEventCreate(&e0); (void)hipEventCreate(&e1); }
    }
    void destroy() { if (enabled) { (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); } }
    void reset() {
        im2col_ms = gemm3d_ms = gemm1x1_ms = gn_stats_ms = gn_silu_ms = dwconv_ms = res_add_ms = trilinear_ms = io_norm_ms = 0.0;
        gemm3d_calls = gemm1x1_calls = 0;
    }
    void begin(hipStream_t s) { if (enabled) (void)hipEventRecord(e0, s); }
    void end(hipStream_t s, double& acc) {
        if (!enabled) return;
        (void)hipEventRecord(e1, s); (void)hipEventSynchronize(e1);
        float ms = 0.0f; (void)hipEventElapsedTime(&ms, e0, e1); acc += ms;
    }
};

bool run_conv3d_rows(
    const ::r9700::kernels::BlasLtContext& blas,
    const __hip_bfloat16* in_ndhwc,
    const DevConv3d& conv,
    __hip_bfloat16* col_buf,
    size_t col_cap_bytes,
    __hip_bfloat16* out_ndhwc,
    int32_t t_in, int32_t h, int32_t w,
    int32_t row_start, int32_t num_rows,
    hipStream_t stream, std::string* err,
    StageProfile* prof = nullptr)
{
    if (num_rows <= 0) return true;
    if (conv.k_t == 1 && conv.k_h == 1 && conv.k_w == 1 &&
        conv.pad_t == 0 && conv.pad_h == 0 && conv.pad_w == 0) {
        const __hip_bfloat16* src = in_ndhwc + static_cast<int64_t>(row_start) * conv.c_in;
        if (prof) { prof->begin(stream); ++prof->gemm1x1_calls; }
        bool ok = blas.linear_bf16(src, conv.w_ok, conv.bias, out_ndhwc,
                                   num_rows, conv.c_out, conv.c_in, stream, err);
        if (prof) prof->end(stream, prof->gemm1x1_ms);
        return ok;
    }
    const int32_t k_dim = conv.c_in * conv.k_t * conv.k_h * conv.k_w;
    const size_t row_bytes = static_cast<size_t>(k_dim) * sizeof(__hip_bfloat16);
    size_t max_rows = row_bytes > 0 ? (col_cap_bytes / row_bytes) : 1;
    if (max_rows >= 64) max_rows = (max_rows / 64) * 64;
    if (max_rows == 0) max_rows = 1;
    const int32_t tile_m = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(num_rows), max_rows));
    for (int32_t r = 0; r < num_rows; r += tile_m) {
        const int32_t cur_m = std::min(tile_m, num_rows - r);
        if (prof) prof->begin(stream);
        kernels::launch_im2col3d_bf16_tile(
            in_ndhwc, col_buf, t_in, h, w, conv.c_in,
            conv.k_t, conv.k_h, conv.k_w, conv.pad_t, conv.pad_h, conv.pad_w,
            row_start + r, cur_m, stream);
        if (prof) { prof->end(stream, prof->im2col_ms); prof->begin(stream); ++prof->gemm3d_calls; }
        if (!blas.linear_bf16(col_buf, conv.w_ok, conv.bias,
                              out_ndhwc + static_cast<int64_t>(r) * conv.c_out,
                              cur_m, conv.c_out, k_dim, stream, err)) {
            return false;
        }
        if (prof) prof->end(stream, prof->gemm3d_ms);
    }
    return true;
}

void compute_clip_stats(
    const __hip_bfloat16* x_clip, const DevGroupNorm& gn,
    float* d_sum, float* d_sq, float* d_mean, float* d_rstd,
    int32_t batch, int32_t t, int32_t h, int32_t w, hipStream_t stream)
{
    kernels::launch_group_norm_stats_ndhwc(
        x_clip, d_sum, d_sq, batch, t, h, w, gn.channels, gn.num_groups, stream);
    const int64_t elems = static_cast<int64_t>(t) * h * w * (gn.channels / gn.num_groups);
    kernels::launch_group_norm_finalize_stats(
        d_sum, d_sq, d_mean, d_rstd, batch, gn.num_groups, elems, gn.eps, stream);
}

} // namespace

struct LatentUpscaler3D::GpuState {
    ::r9700::kernels::BlasLtContext blas;
    int32_t max_batch = 0, max_t = 0, max_hw = 0, max_slab_t = 0, total_res_blocks = 0;
    size_t col_cap_bytes = 0;
    float *d_latents_mean = nullptr, *d_latents_std = nullptr;
    std::vector<float> cached_mean, cached_std;

    DevConv3d conv_in{}, conv_out{};
    DevGroupNorm norm_out{};
    __hip_bfloat16 *d_embed0_w = nullptr, *d_embed0_b = nullptr;
    __hip_bfloat16 *d_embed2_w = nullptr, *d_embed2_b = nullptr;
    __hip_bfloat16 *d_all_emb_w = nullptr, *d_all_emb_b = nullptr;
    std::vector<DevResBlock> in_res, out_res;
    std::vector<DevTempBlock> in_temp, out_temp;

    __hip_bfloat16 *d_x_clip = nullptr, *d_h_clip = nullptr;
    __hip_bfloat16 *d_slab0 = nullptr, *d_slab1 = nullptr, *d_col_buf = nullptr;
    float *d_gn_sum = nullptr, *d_gn_sq = nullptr, *d_gn_mean = nullptr, *d_gn_rstd = nullptr;
    __hip_bfloat16 *d_emb_in = nullptr, *d_emb_mid = nullptr, *d_emb_out = nullptr, *d_all_mod = nullptr;
    float *d_io_in = nullptr, *d_io_out = nullptr;
};

bool LatentUpscaler3D::stage_weights_and_workspace_gpu(
    VmmPool& pool, int32_t max_batch, int32_t max_t,
    int32_t max_in_h, int32_t max_in_w, int32_t max_out_h, int32_t max_out_w,
    hipStream_t stream, std::string* err)
{
    if (cfg_.model_channels <= 0) {
        if (err) *err = "LatentUpscaler3D weights not loaded";
        return false;
    }
    const UpscalerVramBudget budget =
        estimate_vram_budget(max_batch, max_t, max_in_h, max_in_w, max_out_h, max_out_w);
    if (!pool.has_active_stage() || pool.stage_mapped_bytes() < budget.total_stage_bytes) {
        void* base = pool.allocate_stage(budget.vmm_aligned_bytes, err);
        if (!base) return false;
        staged_base_ = base;
        staged_bytes_ = budget.vmm_aligned_bytes;
    } else {
        pool.sub_reset(0);
        staged_base_ = pool.stage_base();
        staged_bytes_ = pool.stage_mapped_bytes();
    }
    if (gpu_ && gpu_deleter_) gpu_deleter_(gpu_);
    gpu_deleter_ = [](GpuState* p) { if (p) { p->blas.release(); delete p; } };
    gpu_ = new GpuState();

    const int32_t C = cfg_.model_channels, G = cfg_.num_groups;
    const int32_t max_hw = std::max(max_in_h * max_in_w, max_out_h * max_out_w);
    const int32_t halo = std::max(1, cfg_.temporal_kernel / 2);
    const int32_t max_slab_t = std::min(max_t, cfg_.slab_frames + 2 * halo);
    const int32_t total_res = static_cast<int32_t>(in_res_.size() + out_res_.size());

    gpu_->max_batch = max_batch; gpu_->max_t = max_t; gpu_->max_hw = max_hw;
    gpu_->max_slab_t = max_slab_t;
    const size_t max_conv_w_bytes = max_conv_weight_bytes();
    gpu_->col_cap_bytes = ((std::max(budget.l3_im2col_col_bytes, max_conv_w_bytes) + 255ULL) & ~255ULL);
    gpu_->total_res_blocks = total_res;

    auto alloc_bf16 = [&](size_t n) { return static_cast<__hip_bfloat16*>(pool.sub_alloc(n * 2, 256)); };
    auto alloc_f32 = [&](size_t n) { return static_cast<float*>(pool.sub_alloc(n * 4, 256)); };

    gpu_->d_col_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(gpu_->col_cap_bytes, 256));
    void* blas_ws = pool.sub_alloc(budget.blas_workspace_bytes, 256);
    if (!gpu_->d_col_buf || !blas_ws) {
        if (err) *err = "VmmPool sub_alloc failed for d_col_buf or BlasLt workspace";
        return false;
    }
    if (!gpu_->blas.init(budget.blas_workspace_bytes, blas_ws, err)) return false;

    const size_t clip_elems = static_cast<size_t>(max_batch) * max_t * max_hw * C;
    const size_t slab_elems = static_cast<size_t>(max_slab_t) * max_hw * C;
    gpu_->d_x_clip = alloc_bf16(clip_elems);
    gpu_->d_h_clip = alloc_bf16(clip_elems);
    gpu_->d_slab0 = alloc_bf16(slab_elems);
    gpu_->d_slab1 = alloc_bf16(slab_elems);
    gpu_->d_io_in = alloc_f32(static_cast<size_t>(max_batch) * cfg_.in_channels * max_t * max_hw);
    gpu_->d_io_out = alloc_f32(static_cast<size_t>(max_batch) * cfg_.out_channels * max_t * max_hw);
    gpu_->d_gn_sum = alloc_f32(static_cast<size_t>(max_batch) * G);
    gpu_->d_gn_sq = alloc_f32(static_cast<size_t>(max_batch) * G);
    gpu_->d_gn_mean = alloc_f32(static_cast<size_t>(max_batch) * G);
    gpu_->d_gn_rstd = alloc_f32(static_cast<size_t>(max_batch) * G);
    gpu_->d_latents_mean = alloc_f32(latents_mean_.size());
    gpu_->d_latents_std = alloc_f32(latents_std_.size());
    gpu_->d_emb_in = alloc_bf16(16);
    gpu_->d_emb_mid = alloc_bf16(embed_0_.out_features);
    gpu_->d_emb_out = alloc_bf16(embed_2_.out_features);
    gpu_->d_all_mod = alloc_bf16(static_cast<size_t>(total_res) * 2 * C);

    PinnedStagingBuffer h2d_stage;
    if (!h2d_stage.init()) {
        if (err) *err = "hipHostMalloc failed for Upscaler3D H2D staging";
        return false;
    }
    auto stage_h2d = [&](void* dst, const void* src, size_t nb, const char* what) -> bool {
        if (h2d_stage.h2d(dst, src, nb, stream)) return true;
        if (err) *err = std::string(what) + ": pinned H2D failed";
        return false;
    };

    auto stage_gn = [&](const GroupNormHostView& s, DevGroupNorm& d) -> bool {
        d.channels = s.channels; d.num_groups = s.num_groups; d.eps = s.eps;
        d.weight = alloc_bf16(s.channels); d.bias = alloc_bf16(s.channels);
        if (!d.weight || !d.bias) {
            if (err) *err = "VmmPool sub_alloc failed in stage_gn";
            return false;
        }
        return stage_h2d(d.weight, s.weight, s.channels * 2, "gn.w") &&
               stage_h2d(d.bias, s.bias, s.channels * 2, "gn.b");
    };
    auto stage_conv = [&](const Conv3dHostView& s, DevConv3d& d) -> bool {
        d.c_in = s.in_channels; d.c_out = s.out_channels;
        d.k_t = s.k_t; d.k_h = s.k_h; d.k_w = s.k_w;
        d.pad_t = s.pad_t; d.pad_h = s.pad_h; d.pad_w = s.pad_w;
        const size_t n = static_cast<size_t>(s.out_channels) * s.in_channels * s.k_t * s.k_h * s.k_w;
        d.w_ok = alloc_bf16(n);
        if (!d.w_ok) {
            if (err) *err = "VmmPool sub_alloc failed in stage_conv";
            return false;
        }
        if (n * 2 > gpu_->col_cap_bytes) {
            if (err) {
                *err = "Conv3D weight bytes (" + std::to_string(n * 2) +
                       ") exceed col_cap_bytes (" + std::to_string(gpu_->col_cap_bytes) + ")";
            }
            return false;
        }
        if (!stage_h2d(gpu_->d_col_buf, s.weight, n * 2, "conv.w")) return false;
        kernels::launch_repack_conv3d_weight_oikdhw_to_ok(
            gpu_->d_col_buf, d.w_ok, s.out_channels, s.in_channels, s.k_t, s.k_h, s.k_w, stream);
        if (s.bias) {
            d.bias = alloc_bf16(s.out_channels);
            if (!d.bias) {
                if (err) *err = "VmmPool sub_alloc failed for conv.b";
                return false;
            }
            if (!stage_h2d(d.bias, s.bias, s.out_channels * 2, "conv.b")) return false;
        }
        return true;
    };
    auto stage_lin = [&](const LinearHostView& s, __hip_bfloat16*& dw, __hip_bfloat16*& db) -> bool {
        const size_t wn = static_cast<size_t>(s.out_features) * s.in_features;
        dw = alloc_bf16(wn);
        if (!dw) {
            if (err) *err = "VmmPool sub_alloc failed in stage_lin";
            return false;
        }
        if (!stage_h2d(dw, s.weight, wn * 2, "lin.w")) return false;
        if (s.bias) {
            db = alloc_bf16(s.out_features);
            if (!db) {
                if (err) *err = "VmmPool sub_alloc failed for lin.b";
                return false;
            }
            if (!stage_h2d(db, s.bias, s.out_features * 2, "lin.b")) return false;
        }
        return true;
    };

    if (!stage_conv(conv_in_, gpu_->conv_in) || !stage_gn(norm_out_, gpu_->norm_out) ||
        !stage_conv(conv_out_, gpu_->conv_out) || !stage_lin(embed_0_, gpu_->d_embed0_w, gpu_->d_embed0_b) ||
        !stage_lin(embed_2_, gpu_->d_embed2_w, gpu_->d_embed2_b)) return false;

    const int32_t emb_ch = cfg_.emb_channels;
    std::vector<uint16_t> h_emb_w(static_cast<size_t>(total_res) * 2 * C * emb_ch, 0);
    std::vector<uint16_t> h_emb_b(static_cast<size_t>(total_res) * 2 * C, 0);
    int32_t mod_cursor = 0;
    auto stage_res_vec = [&](const std::vector<ResBlockEmb3DDesc>& sv, std::vector<DevResBlock>& dv) -> bool {
        dv.resize(sv.size());
        for (size_t i = 0; i < sv.size(); ++i) {
            if (!stage_gn(sv[i].in_norm, dv[i].in_norm) || !stage_conv(sv[i].in_conv, dv[i].in_conv) ||
                !stage_gn(sv[i].out_norm, dv[i].out_norm) || !stage_conv(sv[i].out_conv, dv[i].out_conv)) return false;
            dv[i].mod_slot = mod_cursor;
            std::memcpy(h_emb_w.data() + static_cast<size_t>(mod_cursor) * 2 * C * emb_ch,
                        sv[i].emb_proj.weight, static_cast<size_t>(2 * C * emb_ch) * 2);
            if (sv[i].emb_proj.bias)
                std::memcpy(h_emb_b.data() + static_cast<size_t>(mod_cursor) * 2 * C, sv[i].emb_proj.bias, static_cast<size_t>(2 * C) * 2);
            ++mod_cursor;
        }
        return true;
    };
    auto stage_temp_vec = [&](const std::vector<TemporalConvDesc>& sv, std::vector<DevTempBlock>& dv) -> bool {
        dv.resize(sv.size());
        for (size_t i = 0; i < sv.size(); ++i) {
            if (!stage_gn(sv[i].norm, dv[i].norm) || !stage_conv(sv[i].pwconv, dv[i].pw_conv)) return false;
            dv[i].dw_kt = sv[i].dwconv.k_t;
            const size_t dwn = static_cast<size_t>(sv[i].dwconv.out_channels) * sv[i].dwconv.k_t;
            dv[i].dw_weight = alloc_bf16(dwn);
            if (!dv[i].dw_weight || !stage_h2d(dv[i].dw_weight, sv[i].dwconv.weight, dwn * 2, "dw.w")) return false;
            if (sv[i].dwconv.bias) {
                dv[i].dw_bias = alloc_bf16(sv[i].dwconv.out_channels);
                if (!dv[i].dw_bias || !stage_h2d(dv[i].dw_bias, sv[i].dwconv.bias, sv[i].dwconv.out_channels * 2, "dw.b")) return false;
            }
        }
        return true;
    };
    if (!stage_res_vec(in_res_, gpu_->in_res) || !stage_temp_vec(in_temp_, gpu_->in_temp) ||
        !stage_res_vec(out_res_, gpu_->out_res) || !stage_temp_vec(out_temp_, gpu_->out_temp)) return false;

    gpu_->d_all_emb_w = alloc_bf16(h_emb_w.size());
    gpu_->d_all_emb_b = alloc_bf16(h_emb_b.size());
    if (!gpu_->d_all_emb_w || !gpu_->d_all_emb_b || !gpu_->d_all_mod) {
        if (err) *err = "VmmPool sub_alloc exhausted";
        return false;
    }
    if (!stage_h2d(gpu_->d_all_emb_w, h_emb_w.data(), h_emb_w.size() * 2, "emb_w") ||
        !stage_h2d(gpu_->d_all_emb_b, h_emb_b.data(), h_emb_b.size() * 2, "emb_b") ||
        !stage_h2d(gpu_->d_latents_mean, latents_mean_.data(), latents_mean_.size() * 4, "mean") ||
        !stage_h2d(gpu_->d_latents_std, latents_std_.data(), latents_std_.size() * 4, "std")) return false;
    gpu_->cached_mean = latents_mean_; gpu_->cached_std = latents_std_;
    return check_hip(hipStreamSynchronize(stream), "stage sync", err);
}

bool LatentUpscaler3D::upscale_gpu(
    const float* d_in_ncthw, float* d_out_ncthw,
    int32_t batch, int32_t t, int32_t in_h, int32_t in_w, int32_t out_h, int32_t out_w,
    hipStream_t stream, std::string* err)
{
    if (!gpu_) { if (err) *err = "upscale_gpu called before stage"; return false; }
    const int32_t C = cfg_.model_channels, in_hw = in_h * in_w, out_hw = out_h * out_w;
    if (batch > gpu_->max_batch || t > gpu_->max_t || std::max(in_hw, out_hw) > gpu_->max_hw) {
        if (err) *err = "upscale_gpu exceeds staged capacity";
        return false;
    }
    if (gpu_->cached_mean != latents_mean_ || gpu_->cached_std != latents_std_) {
        if (!pinned_h2d_once(gpu_->d_latents_mean, latents_mean_.data(), latents_mean_.size() * 4, stream) ||
            !pinned_h2d_once(gpu_->d_latents_std, latents_std_.data(), latents_std_.size() * 4, stream)) {
            if (err) *err = "pinned H2D mean/std failed";
            return false;
        }
        gpu_->cached_mean = latents_mean_; gpu_->cached_std = latents_std_;
    }

    const float scale = 0.5f * (static_cast<float>(out_w) / in_w + static_cast<float>(out_h) / in_h);
    if (!check_hip(hipMemsetD16Async(gpu_->d_emb_in, f32_to_bf16_rne(scale - 1.0f), 1, stream), "emb_in", err) ||
        !gpu_->blas.linear_bf16(gpu_->d_emb_in, gpu_->d_embed0_w, gpu_->d_embed0_b, gpu_->d_emb_mid, 1, embed_0_.out_features, embed_0_.in_features, stream, err))
        return false;
    kernels::launch_silu_bf16(gpu_->d_emb_mid, gpu_->d_emb_mid, embed_0_.out_features, stream);
    if (!gpu_->blas.linear_bf16(gpu_->d_emb_mid, gpu_->d_embed2_w, gpu_->d_embed2_b, gpu_->d_emb_out, 1, embed_2_.out_features, embed_2_.in_features, stream, err))
        return false;
    kernels::launch_silu_bf16(gpu_->d_emb_out, gpu_->d_emb_out, embed_2_.out_features, stream);
    if (!gpu_->blas.linear_bf16(gpu_->d_emb_out, gpu_->d_all_emb_w, gpu_->d_all_emb_b, gpu_->d_all_mod, 1, gpu_->total_res_blocks * 2 * C, cfg_.emb_channels, stream, err))
        return false;

    __hip_bfloat16 *d_x = gpu_->d_x_clip, *d_h = gpu_->d_h_clip;
    StageProfile prof;
    prof.init();
    prof.begin(stream);
    kernels::launch_latent_SecondNorm_ncthw_to_ndhwc(
        d_in_ncthw, gpu_->d_latents_mean, gpu_->d_latents_std, d_h, batch, cfg_.in_channels, t, in_h, in_w, stream);
    prof.end(stream, prof.io_norm_ms);
    for (int32_t bi = 0; bi < batch; ++bi) {
        if (!run_conv3d_rows(gpu_->blas, d_h + static_cast<int64_t>(bi) * t * in_hw * cfg_.in_channels,
                             gpu_->conv_in, gpu_->d_col_buf, gpu_->col_cap_bytes,
                             d_x + static_cast<int64_t>(bi) * t * in_hw * C, t, in_h, in_w, 0, t * in_hw, stream, err, &prof)) {
            prof.destroy();
            return false;
        }
    }

    const auto slabs_h1 = build_temporal_slabs(t, 1, cfg_.slab_frames);
    const auto slabs_tk = build_temporal_slabs(t, std::max(1, cfg_.temporal_kernel / 2), cfg_.slab_frames);

    auto run_stage = [&](const std::vector<UpscalerStageSlot>& sched,
                         const std::vector<DevResBlock>& res_v,
                         const std::vector<DevTempBlock>& temp_v,
                         int32_t cur_h, int32_t cur_w) -> bool {
        const int32_t hw = cur_h * cur_w;
        for (const auto& slot : sched) {
            if (slot.kind == UpscalerBlockKind::ResBlockEmb3D) {
                const DevResBlock& rb = res_v[static_cast<size_t>(slot.sub_index)];
                const __hip_bfloat16* mod_scale = gpu_->d_all_mod + static_cast<size_t>(rb.mod_slot) * 2 * C;
                const __hip_bfloat16* mod_shift = mod_scale + C;
                prof.begin(stream);
                compute_clip_stats(d_x, rb.in_norm, gpu_->d_gn_sum, gpu_->d_gn_sq, gpu_->d_gn_mean, gpu_->d_gn_rstd, batch, t, cur_h, cur_w, stream);
                prof.end(stream, prof.gn_stats_ms);
                for (const auto& s : slabs_h1) {
                    const int32_t ts = s.b - s.a, toff = s.t0 - s.a, tlen = s.t1 - s.t0;
                    for (int32_t bi = 0; bi < batch; ++bi) {
                        prof.begin(stream);
                        kernels::launch_fused_group_norm_mod_silu_ndhwc(
                            d_x + (static_cast<int64_t>(bi) * t + s.a) * hw * C, rb.in_norm.weight, rb.in_norm.bias,
                            gpu_->d_gn_mean + bi * rb.in_norm.num_groups, gpu_->d_gn_rstd + bi * rb.in_norm.num_groups,
                            nullptr, nullptr, gpu_->d_slab0, 1, ts, cur_h, cur_w, C, rb.in_norm.num_groups, stream);
                        prof.end(stream, prof.gn_silu_ms);
                        if (!run_conv3d_rows(gpu_->blas, gpu_->d_slab0, rb.in_conv, gpu_->d_col_buf, gpu_->col_cap_bytes,
                                             d_h + (static_cast<int64_t>(bi) * t + s.t0) * hw * C, ts, cur_h, cur_w, toff * hw, tlen * hw, stream, err, &prof))
                            return false;
                    }
                }
                prof.begin(stream);
                compute_clip_stats(d_h, rb.out_norm, gpu_->d_gn_sum, gpu_->d_gn_sq, gpu_->d_gn_mean, gpu_->d_gn_rstd, batch, t, cur_h, cur_w, stream);
                prof.end(stream, prof.gn_stats_ms);
                for (const auto& s : slabs_h1) {
                    const int32_t ts = s.b - s.a, toff = s.t0 - s.a, tlen = s.t1 - s.t0;
                    for (int32_t bi = 0; bi < batch; ++bi) {
                        prof.begin(stream);
                        kernels::launch_fused_group_norm_mod_silu_ndhwc(
                            d_h + (static_cast<int64_t>(bi) * t + s.a) * hw * C, rb.out_norm.weight, rb.out_norm.bias,
                            gpu_->d_gn_mean + bi * rb.out_norm.num_groups, gpu_->d_gn_rstd + bi * rb.out_norm.num_groups,
                            mod_scale, mod_shift, gpu_->d_slab0, 1, ts, cur_h, cur_w, C, rb.out_norm.num_groups, stream);
                        prof.end(stream, prof.gn_silu_ms);
                        if (!run_conv3d_rows(gpu_->blas, gpu_->d_slab0, rb.out_conv, gpu_->d_col_buf, gpu_->col_cap_bytes,
                                             gpu_->d_slab1, ts, cur_h, cur_w, toff * hw, tlen * hw, stream, err, &prof))
                            return false;
                        prof.begin(stream);
                        kernels::launch_residual_add_slab_ndhwc(
                            d_x + static_cast<int64_t>(bi) * t * hw * C, gpu_->d_slab1, s.t0, 0, tlen, t, tlen, cur_h, cur_w, C, stream);
                        prof.end(stream, prof.res_add_ms);
                    }
                }
            } else {
                const DevTempBlock& tc = temp_v[static_cast<size_t>(slot.sub_index)];
                prof.begin(stream);
                compute_clip_stats(d_x, tc.norm, gpu_->d_gn_sum, gpu_->d_gn_sq, gpu_->d_gn_mean, gpu_->d_gn_rstd, batch, t, cur_h, cur_w, stream);
                prof.end(stream, prof.gn_stats_ms);
                for (const auto& s : slabs_tk) {
                    const int32_t ts = s.b - s.a, toff = s.t0 - s.a, tlen = s.t1 - s.t0;
                    for (int32_t bi = 0; bi < batch; ++bi) {
                        prof.begin(stream);
                        kernels::launch_fused_group_norm_mod_silu_ndhwc(
                            d_x + (static_cast<int64_t>(bi) * t + s.a) * hw * C, tc.norm.weight, tc.norm.bias,
                            gpu_->d_gn_mean + bi * tc.norm.num_groups, gpu_->d_gn_rstd + bi * tc.norm.num_groups,
                            nullptr, nullptr, gpu_->d_slab0, 1, ts, cur_h, cur_w, C, tc.norm.num_groups, stream);
                        prof.end(stream, prof.gn_silu_ms);
                        prof.begin(stream);
                        kernels::launch_temporal_dwconv_ndhwc(
                            gpu_->d_slab0, tc.dw_weight, tc.dw_bias, gpu_->d_slab1, 1, ts, toff, tlen, cur_h, cur_w, C, tc.dw_kt, stream);
                        prof.end(stream, prof.dwconv_ms);
                        if (!run_conv3d_rows(gpu_->blas, gpu_->d_slab1, tc.pw_conv, gpu_->d_col_buf, gpu_->col_cap_bytes,
                                             d_h + (static_cast<int64_t>(bi) * t + s.t0) * hw * C, tlen, cur_h, cur_w, 0, tlen * hw, stream, err, &prof))
                            return false;
                    }
                }
                prof.begin(stream);
                kernels::launch_residual_add_slab_ndhwc(d_x, d_h, 0, 0, batch * t, batch * t, batch * t, cur_h, cur_w, C, stream);
                prof.end(stream, prof.res_add_ms);
            }
        }
        return true;
    };

    if (!run_stage(in_schedule_, gpu_->in_res, gpu_->in_temp, in_h, in_w)) { prof.destroy(); return false; }
    prof.begin(stream);
    kernels::launch_trilinear_upsample3d_ndhwc(d_x, d_h, batch, t, in_h, in_w, t, out_h, out_w, C, stream);
    prof.end(stream, prof.trilinear_ms);
    std::swap(d_x, d_h);
    if (!run_stage(out_schedule_, gpu_->out_res, gpu_->out_temp, out_h, out_w)) { prof.destroy(); return false; }

    prof.begin(stream);
    compute_clip_stats(d_x, gpu_->norm_out, gpu_->d_gn_sum, gpu_->d_gn_sq, gpu_->d_gn_mean, gpu_->d_gn_rstd, batch, t, out_h, out_w, stream);
    prof.end(stream, prof.gn_stats_ms);
    for (const auto& s : slabs_h1) {
        const int32_t ts = s.b - s.a, toff = s.t0 - s.a, tlen = s.t1 - s.t0;
        for (int32_t bi = 0; bi < batch; ++bi) {
            prof.begin(stream);
            kernels::launch_fused_group_norm_mod_silu_ndhwc(
                d_x + (static_cast<int64_t>(bi) * t + s.a) * out_hw * C, gpu_->norm_out.weight, gpu_->norm_out.bias,
                gpu_->d_gn_mean + bi * gpu_->norm_out.num_groups, gpu_->d_gn_rstd + bi * gpu_->norm_out.num_groups,
                nullptr, nullptr, gpu_->d_slab0, 1, ts, out_h, out_w, C, gpu_->norm_out.num_groups, stream);
            prof.end(stream, prof.gn_silu_ms);
            if (!run_conv3d_rows(gpu_->blas, gpu_->d_slab0, gpu_->conv_out, gpu_->d_col_buf, gpu_->col_cap_bytes,
                                 d_h + (static_cast<int64_t>(bi) * t + s.t0) * out_hw * cfg_.out_channels,
                                 ts, out_h, out_w, toff * out_hw, tlen * out_hw, stream, err, &prof)) {
                prof.destroy();
                return false;
            }
        }
    }
    prof.begin(stream);
    kernels::launch_latent_denorm_ndhwc_to_ncthw(d_h, gpu_->d_latents_mean, gpu_->d_latents_std, d_out_ncthw, batch, cfg_.out_channels, t, out_h, out_w, stream);
    prof.end(stream, prof.io_norm_ms);
    if (prof.enabled) {
        std::printf("  [Profile] im2col=%.2f ms | gemm3d=%.2f ms (%d) | gemm1x1=%.2f ms (%d) | gn_stats=%.2f ms | gn_silu=%.2f ms | dwconv=%.2f ms | res_add=%.2f ms | trilinear=%.2f ms | io_norm=%.2f ms\n",
                    prof.im2col_ms, prof.gemm3d_ms, prof.gemm3d_calls, prof.gemm1x1_ms, prof.gemm1x1_calls,
                    prof.gn_stats_ms, prof.gn_silu_ms, prof.dwconv_ms, prof.res_add_ms, prof.trilinear_ms, prof.io_norm_ms);
    }
    prof.destroy();
    return true;
}

bool LatentUpscaler3D::upscale_host_to_host(
    const float* h_in_ncthw, float* h_out_ncthw,
    int32_t batch, int32_t t, int32_t in_h, int32_t in_w, int32_t out_h, int32_t out_w,
    hipStream_t stream, std::string* err)
{
    if (!gpu_ || !gpu_->d_io_in || !gpu_->d_io_out) {
        if (err) *err = "upscale_host_to_host requires active GPU stage";
        return false;
    }
    const size_t in_b = static_cast<size_t>(batch) * cfg_.in_channels * t * in_h * in_w * 4;
    const size_t out_b = static_cast<size_t>(batch) * cfg_.out_channels * t * out_h * out_w * 4;
    PinnedStagingBuffer io_stage;
    if (!io_stage.h2d(gpu_->d_io_in, h_in_ncthw, in_b, stream)) {
        if (err) *err = "h2d: pinned H2D failed";
        return false;
    }
    if (!upscale_gpu(gpu_->d_io_in, gpu_->d_io_out, batch, t, in_h, in_w, out_h, out_w, stream, err)) {
        return false;
    }
    if (!io_stage.d2h(h_out_ncthw, gpu_->d_io_out, out_b, stream)) {
        if (err) *err = "d2h: pinned D2H failed";
        return false;
    }
    return check_hip(hipStreamSynchronize(stream), "sync", err);
}

void LatentUpscaler3D::release_gpu(VmmPool* pool) {
    if (gpu_ && gpu_deleter_) gpu_deleter_(gpu_);
    gpu_ = nullptr; gpu_deleter_ = nullptr;
    staged_base_ = nullptr; staged_bytes_ = 0;
    if (pool) pool->release_stage();
}

} // namespace r9700::upscaler_3d
