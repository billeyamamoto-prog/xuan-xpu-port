#include "app/h3_full_parity_runner.hpp"
#include "app/h3_pipeline_runner.hpp"
#include "app/h3_release_manifest.hpp"
#include "app/h3_stage_a_frontend.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"
#include "codecs/qwen3vl/qwen3vl_encoder.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "codecs/video_vae/av_mux_io.hpp"
#include "codecs/video_vae/video_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_gpu.hpp"
#include "models/h3/h3_model.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors_writer.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <thread>

namespace r9700::app {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

uint64_t read_vram_used_bytes() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) dev = 0;
    char bdf_raw[64] = {};
    if (hipDeviceGetPCIBusId(bdf_raw, static_cast<int>(sizeof(bdf_raw)), dev) == hipSuccess && bdf_raw[0] != '\0') {
        std::string bdf(bdf_raw);
        while (!bdf.empty() && std::isspace(static_cast<unsigned char>(bdf.back()))) bdf.pop_back();
        for (char& ch : bdf) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const fs::path sysfs_vram = fs::path("/sys/bus/pci/devices") / bdf / "mem_info_vram_used";
        std::ifstream ifs(sysfs_vram);
        std::string val_str;
        if (ifs.is_open() && (ifs >> val_str)) {
            char* endp = nullptr;
            const unsigned long long v = std::strtoull(val_str.c_str(), &endp, 10);
            if (endp != val_str.c_str()) return static_cast<uint64_t>(v);
        }
    }
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
        return static_cast<uint64_t>(total_b - free_b);
    }
    return 0;
}

int64_t read_pf_count() {
    FILE* fp = ::popen("(dmesg 2>/dev/null || journalctl -k -n 500 --no-pager 2>/dev/null) | grep -icE 'amdgpu.*fault|kfd.*fault|page fault|vm fault'", "r");
    if (!fp) return 0;
    char b[128] = {}; int64_t n = std::fgets(b, sizeof(b), fp) ? std::strtoll(b, nullptr, 10) : 0;
    ::pclose(fp); return n;
}

struct PersistentBackendStreams {
    hipStream_t compute = nullptr;
    hipStream_t dma_0 = nullptr;
    hipStream_t dma_1 = nullptr;

    PersistentBackendStreams() = default;
    PersistentBackendStreams(const PersistentBackendStreams&) = delete;
    PersistentBackendStreams& operator=(const PersistentBackendStreams&) = delete;

    bool ensure_created(std::string* err) {
        if (compute && dma_0 && dma_1) return true;
        release();
        if (hipStreamCreate(&compute) != hipSuccess ||
            hipStreamCreateWithFlags(&dma_0, hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&dma_1, hipStreamNonBlocking) != hipSuccess) {
            release();
            if (err) *err = "persistent hipStreamCreate failed";
            return false;
        }
        return true;
    }

    void release() noexcept {
        if (dma_1) { (void)hipStreamDestroy(dma_1); dma_1 = nullptr; }
        if (dma_0) { (void)hipStreamDestroy(dma_0); dma_0 = nullptr; }
        if (compute) { (void)hipStreamDestroy(compute); compute = nullptr; }
    }

    ~PersistentBackendStreams() {
        if (compute || dma_0 || dma_1) release();
    }
};

struct E2EState {
    std::string run_id, run_dir, cond_path, latent_path, upscaled_path;
    bool has_upscaled = false;
    StageGateMetrics metrics[4]{};
} g_st;
VmmPool g_pool;
PersistentBackendStreams g_streams;
uint64_t g_vram_base = 0;
bool g_warmed = false;

__attribute__((constructor(101))) void force_eager_hip_module_loading() {
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "0", 0);
    ::setenv("HIP_DISABLE_LAZY_LOADING", "1", 0);
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
}

void update_peak(size_t i, uint64_t ex = 0) {
    g_st.metrics[i].peak_vram_mib = std::max({g_st.metrics[i].peak_vram_mib, read_vram_used_bytes() >> 20, ex, uint64_t{1}});
}

bool ensure_gpu_baseline(std::string* err) {
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "0", 0);
    ::setenv("HIP_DISABLE_LAZY_LOADING", "1", 0);
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    if (hipSetDevice(0) != hipSuccess) { if (err) *err = "hipSetDevice(0) failed"; return false; }
    if (!g_pool.initialized() && !g_pool.init(0, true, err)) return false;
    if (!g_streams.ensure_created(err)) return false;
    if (g_warmed) return true;
    void *warm = nullptr, *ws = nullptr, *hpin = nullptr;
    hipStream_t s = g_streams.compute;
    hipStream_t s_nb1 = g_streams.dma_0;
    hipStream_t s_nb2 = g_streams.dma_1;
    if (hipMalloc(&warm, 512ULL << 20) != hipSuccess || hipMalloc(&ws, 64ULL << 20) != hipSuccess ||
        hipHostMalloc(&hpin, 4ULL << 20, hipHostMallocDefault) != hipSuccess) {
        if (hpin) (void)hipHostFree(hpin);
        if (ws) (void)hipFree(ws);
        if (warm) (void)hipFree(warm);
        if (err) *err = "GPU warmup alloc failed";
        return false;
    }
    std::memset(hpin, 0, 4ULL << 20);
    (void)hipMemsetAsync(warm, 0, 512ULL << 20, s);
    (void)hipMemcpyAsync(warm, hpin, 4ULL << 20, hipMemcpyHostToDevice, s_nb1);
    (void)hipMemcpyAsync(hpin, warm, 4ULL << 20, hipMemcpyDeviceToHost, s_nb2);

    auto* base_u8 = static_cast<uint8_t*>(warm);
    void* a_ptr = base_u8;                         // 96 MiB
    void* b_ptr = base_u8 + (96ULL << 20);         // 352 MiB
    void* bias_ptr = base_u8 + (448ULL << 20);     // 4 MiB
    void* c_ptr = base_u8 + (452ULL << 20);        // 60 MiB
    auto* wb = static_cast<__hip_bfloat16*>(warm);
    auto* wf = static_cast<float*>(warm);

    kernels::BlasLtContext wblas;
    auto wlin_bf16 = [&](int M, int N, int K) {
        auto* pa = static_cast<const __hip_bfloat16*>(a_ptr);
        auto* pb = static_cast<const __hip_bfloat16*>(b_ptr);
        auto* pbi = static_cast<const __hip_bfloat16*>(bias_ptr);
        auto* pc = static_cast<__hip_bfloat16*>(c_ptr);
        return wblas.linear_bf16(pa, pb, pbi, pc, M, N, K, s, err) &&
               wblas.linear_bf16(pa, pb, nullptr, pc, M, N, K, s, err);
    };
    auto wlin_f32 = [&](int M, int N, int K) {
        auto* pa = static_cast<const float*>(a_ptr);
        auto* pb = static_cast<const float*>(b_ptr);
        auto* pbi = static_cast<const float*>(bias_ptr);
        auto* pc = static_cast<float*>(c_ptr);
        return wblas.linear_f32(pa, pb, pbi, pc, M, N, K, s, err) &&
               wblas.linear_f32(pa, pb, nullptr, pc, M, N, K, s, err);
    };
    const bool ok = wblas.init(64ULL << 20, ws, err) &&
                    // Aligned & unaligned BF16 GEMMs (Qwen3-VL + Stage B Refiner/FinalLayer + Upscaler/VAE)
                    wlin_bf16(16, 16, 16) && wlin_bf16(1, 32256, 5376) && wlin_bf16(3, 32256, 5376) &&
                    wlin_bf16(64, 32256, 5376) && wlin_bf16(17, 5376, 5120) && wlin_bf16(77, 5376, 5120) &&
                    wlin_bf16(512, 5376, 5120) && wlin_bf16(512, 5376, 3584) && wlin_bf16(77, 16128, 5376) &&
                    wlin_bf16(512, 16128, 5376) && wlin_bf16(77, 28672, 5376) && wlin_bf16(512, 14336, 5376) &&
                    wlin_bf16(77, 5376, 14336) && wlin_bf16(512, 5376, 14336) && wlin_bf16(256, 1536, 1536) &&
                    wlin_bf16(2048, 4096, 4096) &&
                    wblas.gemm_bf16_to_f32(static_cast<const __hip_bfloat16*>(a_ptr), static_cast<const __hip_bfloat16*>(b_ptr),
                                           false, static_cast<float*>(c_ptr), 64, 64, 64, 1.0f, 0.0f, s, err) &&
                    wblas.gemm(a_ptr, DType::F16, b_ptr, DType::F16, true, c_ptr, DType::F32,
                               256, 128, 27, 1.0f, 0.0f, nullptr, s, err) &&
                    wblas.gemm(a_ptr, DType::F16, b_ptr, DType::F16, true, c_ptr, DType::F32,
                               1024, 512, 1152, 1.0f, 0.0f, nullptr, s, err) &&
                    wblas.gemm(a_ptr, DType::F16, b_ptr, DType::F16, true, c_ptr, DType::F32,
                               256, 48, 48, 1.0f, 0.0f, nullptr, s, err) &&
                    // Aligned & unaligned FP32 GEMMs (Stage B TimeEmbedder + Video/Audio PatchEmbed & FinalOut + AudioVAE GPU Enc)
                    wlin_f32(16, 16, 16) && wlin_f32(1, 5376, 256) && wlin_f32(9, 5376, 256) &&
                    wlin_f32(9, 5376, 5376) && wlin_f32(250, 5376, 32) && wlin_f32(2048, 5376, 96) &&
                    wlin_f32(4080, 96, 5376) && wlin_f32(250, 32, 5376) && wlin_f32(256, 2048, 2048) &&
                    wlin_f32(512, 96, 7) && wlin_f32(128, 3072, 1024);

    // Warm all HIP TUs across Stages A/B/C/D and secondary HSA hardware queues
    codecs::qwen3vl::kernels_qwen3vl::launch_f32_to_bf16(wf, wb + 1024, 256, s);
    upscaler_3d::kernels::launch_silu_bf16(wb, wb + 1024, 256, s_nb1);
    video_vae::kernels::launch_rmsnorm_bf16(wb, wb + 256, wb + 512, 16, 256, 1e-6f, s_nb2);
    video_vae::gpu_enc_kernels::launch_video_enc_ncthw_to_ndhwc(wf, wb + 2048, DType::F16, 3, 1, 8, 8, false, s);
    audio_vae::launch_snake_beta_f32(wf, wf + 256, wf + 512, wf + 1024, 1, 16, 16, s);
    audio_vae::gpu_enc_kernels::launch_audio_enc_pad_waveform_f32(wf, wf + 2048, 2, 16, 32, s);
    kernels::launch_convrot_quant_i8(wb, static_cast<int8_t*>(c_ptr), static_cast<float*>(bias_ptr), 16, 128, 64, false, true, s);
    kernels::launch_repack_weight_i8_tiled(static_cast<const int8_t*>(a_ptr), static_cast<int8_t*>(b_ptr), 128, 128, s);
    kernels::launch_qk_rmsnorm_rope_split_half_inplace(wb, wb + 8192, wb + 8448, wf + 8192, wf + 8448, 16, 4, 128, 64, 1e-6f, s);
    kernels::AttnQKVDesc qkv{wb, wb + 512, wb + 1024, 1536};
    kernels::launch_attn_dense_wmma(qkv, static_cast<__hip_bfloat16*>(c_ptr), b_ptr, 128, 4, 128, 0.088388f, s);

    // Warm ROCr/HIP Graph kernarg/packet pools for two concurrent 50-layer (~800-node) graphs
    hipGraph_t wgr = nullptr; hipGraphExec_t wge1 = nullptr, wge2 = nullptr;
    if (hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed) == hipSuccess) {
        for (int gi = 0; gi < 800; ++gi) {
            video_vae::kernels::launch_rmsnorm_bf16(wb, wb + 256, wb + 512, 16, 256, 1e-6f, s);
        }
        if (hipStreamEndCapture(s, &wgr) == hipSuccess && wgr) {
            if (hipGraphInstantiate(&wge1, wgr, nullptr, nullptr, 0) == hipSuccess && wge1) (void)hipGraphLaunch(wge1, s);
            if (hipGraphInstantiate(&wge2, wgr, nullptr, nullptr, 0) == hipSuccess && wge2) (void)hipGraphLaunch(wge2, s);
        }
    }
    (void)hipStreamSynchronize(s); (void)hipStreamSynchronize(s_nb1); (void)hipStreamSynchronize(s_nb2);
    if (wge2) (void)hipGraphExecDestroy(wge2);
    if (wge1) (void)hipGraphExecDestroy(wge1);
    if (wgr) (void)hipGraphDestroy(wgr);
    (void)g_pool.allocate_stage(2ULL << 20, err); g_pool.release_stage();
    wblas.release(); (void)hipHostFree(hpin); (void)hipFree(ws); (void)hipFree(warm);
    (void)hipDeviceSynchronize(); (void)hipDeviceGraphMemTrim(0);
    hipMemPool_t dp = nullptr; if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp) (void)hipMemPoolTrimTo(dp, 0);
    (void)hipDeviceSynchronize(); std::this_thread::sleep_for(std::chrono::milliseconds(250));
    g_vram_base = read_vram_used_bytes();
    std::fprintf(stderr, "[VRAM-BASELINE] eager_warmed=%d g_vram_base=%.2f MiB (%llu B)\n",
                 ok ? 1 : 0, static_cast<double>(g_vram_base) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(g_vram_base));
    return (g_warmed = ok);
}

bool release_stage_vmm(const PipelineStagePlan& st, std::string*) {
    (void)hipDeviceSynchronize();
    g_pool.release_stage(); (void)hipDeviceGraphMemTrim(0); hipMemPool_t dp = nullptr;
    if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp) (void)hipMemPoolTrimTo(dp, 0);
    (void)hipDeviceSynchronize(); if (st.stage_index < 4) g_st.metrics[st.stage_index].vmm_released = true;
    return true;
}

uint64_t query_vram_delta_mib(const PipelineStagePlan& st) {
    uint64_t u = read_vram_used_bytes();
    for (int r = 0; r < 20 && u > g_vram_base && ((u - g_vram_base) >> 20) > 16; ++r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); u = read_vram_used_bytes();
    }
    const uint64_t d = (g_vram_base > 0 && u > g_vram_base) ? ((u - g_vram_base) >> 20) : 0ULL;
    std::fprintf(stderr, "[VRAM-GATE] stage=%s (idx=%u) g_vram_base=%.2f MiB (%llu B) post_free_used=%.2f MiB (%llu B) delta_mib=%llu MiB\n",
                 st.stage_id.c_str(), static_cast<unsigned>(st.stage_index), static_cast<double>(g_vram_base) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(g_vram_base), static_cast<double>(u) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(u), static_cast<unsigned long long>(d));
    if (st.stage_index < 4) g_st.metrics[st.stage_index].vmm_post_free_mib = d;
    return d;
}

void finish_stage(size_t i, bool ok, int64_t pf0, Clock::time_point t0) {
    auto& m = g_st.metrics[i]; m.executed = true; m.succeeded = ok;
    m.pf_delta = static_cast<uint64_t>(std::max<int64_t>(0, read_pf_count() - pf0));
    m.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool stage_a(const RenderCliOptions& opts, const FullPipelinePlan& plan, const PipelineStagePlan& st, std::string* err) {
    if (!ensure_gpu_baseline(err)) return false;
    const auto t0 = Clock::now(); const int64_t pf0 = read_pf_count();
    const fs::path op(opts.out_path), bd = (op.has_parent_path() && !op.parent_path().empty()) ? op.parent_path() : fs::path("build");
    g_st = E2EState{}; g_st.run_id = op.stem().empty() ? "h3_e2e" : op.stem().string();
    g_st.run_dir = (bd / ("e2e_" + g_st.run_id)).string(); g_st.cond_path = g_st.run_dir + "/cond_544p.safetensors";
    g_st.latent_path = g_st.run_dir + "/latent_544p.safetensors"; g_st.upscaled_path = g_st.run_dir + "/upscaled_1088p.safetensors";
    std::error_code ec; fs::create_directories(g_st.run_dir, ec);
    const char* ids[4] = {"stage_a_qwen3vl", "stage_b_dit", "stage_c_upscaler", "stage_d_vae_mux"};
    const char* pr[4] = {"INT8_CONVROT", "INT8_CONVROT", "BF16", opts.video_vae_mode == VideoVaeMode::Int8ConvRot ? "INT8_CONVROT_VIDEO_FP32_AUDIO" : "FP16_VIDEO_FP32_AUDIO"};
    for (size_t i = 0; i < 4; ++i) g_st.metrics[i] = {ids[i], plan.stages[i].stage_name, pr[i], plan.stages[i].enabled, false, false, false, false, 0.0, 600000.0, 0, plan.stages[i].vram_limit_mib, 0, 0};
    update_peak(0); std::string evae = plan.models[3].path;
    const fs::path fp16_vae = fs::path(opts.models_dir) / "vae/minimax_h3_video_vae_fp16.safetensors";
    if (opts.overrides.video_vae_path.empty() && fs::exists(fp16_vae)) evae = fp16_vae.string();
    video_vae::VideoVaeEncoderCpu vae_enc; if (!opts.refs.empty() && !vae_enc.load(evae, err)) return false;
    auto encode_ref = [&](const std::vector<float>& rgb, int32_t th, int32_t tw, std::vector<float>& out_c, std::array<int64_t, 5>& sh, std::string* e) {
        int32_t oc = 0, oh = 0, ow = 0;
        return vae_enc.encode_single_frame_f32(rgb.data(), th, tw, out_c, oc, oh, ow, 8, e) && (sh = {1, oc, 1, oh, ow}, true);
    };
    const std::string qpath = st.model_paths.empty() ? plan.models[0].path : st.model_paths[0];
    auto run_qwen = [&](const codecs::qwen3vl::H3EncodedPrompt& ep, std::vector<uint16_t>& emb, int32_t& hs, std::string* e) {
        codecs::qwen3vl::Qwen3VLEncoder qwen; codecs::qwen3vl::Qwen3VLEncoderLimits lim{};
        lim.max_seq_len = std::max<int32_t>(lim.max_seq_len, ((static_cast<int32_t>(ep.expanded_token_ids.size()) + 127) / 128) * 128);
        int32_t tp = 0; for (const auto& sp : ep.vision_spans) tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
        lim.max_vision_patches = std::max<int32_t>(lim.max_vision_patches, ((tp + 3) / 4) * 4);
        hipStream_t s = g_streams.compute;
        if (!s || !qwen.open_and_probe(qpath, lim, e)) return false;
        codecs::qwen3vl::Qwen3VLEncoderOutput qo{};
        const bool ok = qwen.load_stage_a(g_pool, s, e) && qwen.encode(ep, qo, s, e) && (hipStreamSynchronize(s) == hipSuccess);
        update_peak(0); qwen.release_stage_a(g_pool); if (!ok) return false;
        emb.resize(qo.hidden_bf16.size()); std::memcpy(emb.data(), qo.hidden_bf16.data(), emb.size() * 2); hs = qo.hidden_size; return true;
    };
    StageAFrontendRequest req; req.prompt_text = opts.prompt_text; req.ref_image_paths = opts.refs; req.qwen_model_path = qpath;
    req.cache_dir = g_st.run_dir + "/prompt_cache"; req.out_cond_path = g_st.cond_path; req.seed = static_cast<int64_t>(opts.seed);
    req.steps = opts.steps; req.dense_steps = opts.dense_steps; req.spark_topk = opts.spark_topk; req.num_frames = 124;
    req.stage = (opts.resolution == ResolutionMode::Res1088p) ? "1088p" : "544p";
    req.target_w = (opts.resolution == ResolutionMode::Res1088p) ? 1920 : 960; req.target_h = (opts.resolution == ResolutionMode::Res1088p) ? 1088 : 544;
    StageAFrontendResult res{}; const bool ok = run_stage_a_frontend_to_cond(req, run_qwen, encode_ref, res, err);
    g_pool.release_stage(); finish_stage(0, ok, pf0, t0); return ok;
}

bool stage_b(const RenderCliOptions& opts, const FullPipelinePlan& plan, const PipelineStagePlan& st, std::string* err) {
    const auto t0 = Clock::now(); const int64_t pf0 = read_pf_count();
    models::h3::H3CondPackage pkg; if (!models::h3::H3CondIO::load_cond_in(g_st.cond_path, pkg, err)) return false;
    models::h3::H3SampleConfig cfg = pkg.to_sample_config();
    cfg.steps = opts.steps; cfg.dense_steps = opts.dense_steps; cfg.spark_topk = opts.spark_topk; cfg.reuse_kv = opts.reuse_kv;
    std::vector<float> sigs = (static_cast<size_t>(cfg.steps + 1) == pkg.sigmas.size()) ? pkg.sigmas : models::h3::build_simple_sigmas(cfg.steps, cfg.denoise, cfg.shift_v);
    const auto sched = models::h3::collect_unique_timesteps(sigs, cfg.shift_v, cfg.shift_a, cfg.lock_audio, pkg.has_visual_cond(), pkg.has_audio_cond());
    models::h3::H3Model model; models::h3::H3ModelLoadOptions lo{st.model_paths.empty() ? plan.models[1].path : st.model_paths[0], "", 1.0f, cfg.reuse_kv, cfg.lock_audio, 8192};
    if (!model.init(lo, pkg, sched, err)) return (model.release(), false);
    std::vector<float> v_out(pkg.video_numel, 0.0f), a_out(pkg.audio_numel, 0.0f);
    const auto v_sh = pkg.video_shape; const auto a_sh = pkg.audio_shape; const auto st0 = Clock::now();
    const bool ok = models::h3::H3Sampler::sample_host(cfg, sigs, pkg.video_noise, pkg.video_init, v_out.data(), pkg.video_numel, pkg.audio_noise, pkg.audio_init, a_out.data(), pkg.audio_numel,
        [&](const models::h3::H3StepContext& sc, const float* vx, const float* ax, float* vv, float* va, std::string* se) { return model.run_step(sc, vx, ax, vv, va, se); }, err, pkg.has_visual_cond(), pkg.has_audio_cond());
    const double dms = std::chrono::duration<double, std::milli>(Clock::now() - st0).count();
    update_peak(1, static_cast<uint64_t>(std::ceil(model.peak_vram_mib())));
    models::h3::H3LatentOutMetadata md{dms, model.adaln_precomp_ms(), model.lora_fold_ms(), model.peak_vram_mib(), static_cast<int32_t>(sched.step_maps.size()), cfg.reuse_kv};
    const uint64_t vram_pre_rel = read_vram_used_bytes();
    model.release();
    const uint64_t vram_post_model = read_vram_used_bytes();
    pkg.reset(); g_pool.release_stage();
    const uint64_t vram_post_pool = read_vram_used_bytes();
    std::fprintf(stderr, "[STAGE-B-RELEASE] pre_rel=%.2f MiB post_model=%.2f MiB post_pool=%.2f MiB base=%.2f MiB\n",
                 static_cast<double>(vram_pre_rel) / (1024.0 * 1024.0),
                 static_cast<double>(vram_post_model) / (1024.0 * 1024.0),
                 static_cast<double>(vram_post_pool) / (1024.0 * 1024.0),
                 static_cast<double>(g_vram_base) / (1024.0 * 1024.0));
    const bool wok = ok && models::h3::H3CondIO::save_latent_out(g_st.latent_path, v_out.data(), v_sh, a_out.data(), a_sh, md, err);
    finish_stage(1, wok, pf0, t0); return wok;
}

bool stage_c(const RenderCliOptions&, const FullPipelinePlan& plan, const PipelineStagePlan& st, std::string* err) {
    const auto t0 = Clock::now(); const int64_t pf0 = read_pf_count();
    SafetensorsMmap st_in; upscaler_3d::LatentUpscaler3D up;
    if (!st_in.open(g_st.latent_path, err) || !st_in.has("video_latent") || !up.load_and_probe(st.model_paths.empty() ? plan.models[2].path : st.model_paths[0], err)) return false;
    const auto& vt = st_in.at("video_latent");
    const int32_t B = vt.shape[0], C = vt.shape[1], T = vt.shape[2], H = vt.shape[3], W = vt.shape[4], oH = H * 2, oW = W * 2;
    if (!ensure_gpu_baseline(err)) return false;
    hipStream_t s = g_streams.compute;
    std::vector<float> h_out(static_cast<size_t>(B) * C * T * oH * oW, 0.0f);
    const bool ok = up.stage_to_vmm(g_pool, B, T, H, W, oH, oW, s, err) && up.upscale_host_to_host(static_cast<const float*>(vt.host_ptr), h_out.data(), B, T, H, W, oH, oW, s, err);
    update_peak(2); up.release_gpu(&g_pool);
    SafetensorsWriter wr; const bool wok = ok && wr.add_tensor("video_latent", DType::F32, {B, C, T, oH, oW}, h_out.data(), false, err) && wr.write_to_file(g_st.upscaled_path, err);
    g_st.has_upscaled = wok; finish_stage(2, wok, pf0, t0); return wok;
}

bool stage_d(const RenderCliOptions& opts, const FullPipelinePlan& plan, const PipelineStagePlan& st, std::string* err) {
    const auto t0 = Clock::now(); const int64_t pf0 = read_pf_count();
    SafetensorsMmap st_v, st_a; video_vae::VideoVAE vae;
    if (!st_v.open(g_st.has_upscaled ? g_st.upscaled_path : g_st.latent_path, err) || !st_a.open(g_st.latent_path, err) || !st_a.has("audio_latent") || !vae.load_and_probe(st.model_paths.empty() ? plan.models[3].path : st.model_paths[0], err)) return false;
    const char* vk = st_v.has("video_upscaled") ? "video_upscaled" : "video_latent";
    if (!st_v.has(vk)) { if (err) *err = "missing video latent"; return false; }
    const auto &vlat = st_v.at(vk), &alat = st_a.at("audio_latent");
    if (!ensure_gpu_baseline(err)) return false;
    hipStream_t s = g_streams.compute;
    video_vae::VideoVaeGpuSession sess; std::vector<float> f32; int32_t nf = 0, oh = 0, ow = 0;
    const bool vok = video_vae::stage_video_vae_decoder_gpu(vae, g_pool, sess, 7, vae.config().tile_size, vae.config().tile_size, s, err) && video_vae::decode_video_vae_latents_gpu(sess, static_cast<const float*>(vlat.host_ptr), vlat.shape[0], vlat.shape[1], vlat.shape[2], vlat.shape[3], vlat.shape[4], f32, nf, oh, ow, s, err);
    update_peak(3); video_vae::release_video_vae_decoder_gpu(sess); g_pool.release_stage(); if (!vok) return false;
    std::vector<uint8_t> u8(f32.size()); video_vae::convert_rgb_f32_to_u8(f32.data(), u8.data(), f32.size()); std::vector<float>().swap(f32);
    audio_vae::MiniMaxAudioVAE avae; if (!avae.probe_safetensors(st.model_paths.size() > 1 ? st.model_paths[1] : plan.models[4].path, err)) return false;
    const int32_t ab = alat.shape[0], ach = alat.shape[2], at = alat.shape[3], ns = at * avae.schema().hop_length;
    const size_t aw = avae.required_weight_bytes(), aws = avae.required_workspace_bytes(ab, ach, at), ain = alat.nbytes(), aout = static_cast<size_t>(ab) * ach * ns * 4ULL;
    bool aok = g_pool.allocate_stage(aw + aws + ain + aout + (16ULL << 20), err) != nullptr;
    void *daw = aok ? g_pool.sub_alloc(aw + 4096, 256) : nullptr, *daws = aok ? g_pool.sub_alloc(aws + 4096, 256) : nullptr;
    auto *dain = aok ? static_cast<float*>(g_pool.sub_alloc(ain, 256)) : nullptr, *daout = aok ? static_cast<float*>(g_pool.sub_alloc(aout, 256)) : nullptr;
    std::vector<float> pcm(static_cast<size_t>(ach) * ns, 0.0f);
    aok = aok && daw && daws && dain && daout && avae.upload_weights(daw, aw + 4096, s, err) && pinned_h2d_once(dain, alat.host_ptr, ain, s) && avae.decode_gpu(dain, daout, ab, ach, at, daws, aws + 4096, s, err) && pinned_d2h_once(pcm.data(), daout, aout, s) && (hipStreamSynchronize(s) == hipSuccess);
    update_peak(3); avae.release_device(); g_pool.release_stage();
    if (!aok || !video_vae::mux_rgb24_and_planar_f32_audio_mp4(u8.data(), nf, oh, ow, 24, pcm.data(), ach, ns, avae.schema().sample_rate, opts.out_path, err)) return false;
    (void)release_stage_vmm(st, nullptr); (void)query_vram_delta_mib(st); finish_stage(3, true, pf0, t0);
    ReleaseManifest mf; mf.run_id = g_st.run_id; mf.output_mp4_path = opts.out_path; mf.stages.assign(std::begin(g_st.metrics), std::end(g_st.metrics));
    mf.frame_qa = inspect_frame_rgb_u8(u8.data() + static_cast<size_t>(nf / 2) * oh * ow * 3ULL, static_cast<uint32_t>(ow), static_cast<uint32_t>(oh));
    mf.audio_qa = inspect_stereo_audio_f32(pcm.data(), static_cast<uint32_t>(ach), static_cast<size_t>(ns), static_cast<uint32_t>(avae.schema().sample_rate), false);
    const bool gok = finalize_release_manifest(mf); if (!write_release_manifest_atomic(opts.out_path + ".manifest.json", mf, err)) return false;
    if (!gok) { if (err) *err = "manifest gate failed: " + (mf.gate.reasons.empty() ? "unknown" : mf.gate.reasons[0]); return false; }
    std::printf("[ALL STAGE GATES PASSED] Peak=%llu MiB Post-Free=%llu MiB PF_DELTA=%llu\n", static_cast<unsigned long long>(mf.gate.max_peak_vram_mib), static_cast<unsigned long long>(mf.gate.max_vmm_post_free_mib), static_cast<unsigned long long>(mf.gate.total_pf_delta));
    return true;
}
}  // namespace

bool gpu_backend_ensure_baseline(std::string* err) { return ensure_gpu_baseline(err); }
VmmPool& gpu_backend_vmm_pool() { return g_pool; }
hipStream_t gpu_backend_compute_stream() { return g_streams.compute; }
hipStream_t gpu_backend_dma_stream_0() { return g_streams.dma_0; }
hipStream_t gpu_backend_dma_stream_1() { return g_streams.dma_1; }
uint64_t gpu_backend_read_vram_bytes() { return read_vram_used_bytes(); }
int64_t gpu_backend_read_pf_count() { return read_pf_count(); }
uint64_t gpu_backend_release_and_measure_delta_mib(const std::string& stage_code) {
    PipelineStagePlan st{};
    st.stage_id = stage_code;
    st.stage_index = 99;
    (void)release_stage_vmm(st, nullptr);
    return query_vram_delta_mib(st);
}

void register_h3_full_backend();
void register_h3_full_backend() {
    StageBackendCallbacks cb{stage_a, stage_b, stage_c, stage_d, release_stage_vmm, query_vram_delta_mib, [](const ServeCliOptions&, std::string* e) { if (e) *e = "use h3_server"; return kExitGpuPipelineDisabled; }, true};
    set_active_stage_backends(&cb);
}
}  // namespace r9700::app
