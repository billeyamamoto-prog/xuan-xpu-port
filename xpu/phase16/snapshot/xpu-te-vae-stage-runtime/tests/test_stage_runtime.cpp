// tests/test_stage_runtime.cpp — host unit test for xpu-te-vae-stage-runtime.
//
// Compiles WITHOUT SYCL/DPC++ (uses sycl_compat.hpp stubs). Exercises:
//   * StageContext sub-allocator: 256-byte alignment, overflow detection
//   * PinnedStaging: init / h2d / release
//   * dtype_size / tensor_nbytes helpers
//   * stage_weights: allocation + copy + dev_ptr fill
//   * stage_qwen3vl_encoder / stage_video_vae_encoder / stage_audio_vae /
//     stage_video_vae_decoder: config validation, null-buffer errors, OOM
//
// Build: g++ -O2 -std=c++20 -I include tests/test_stage_runtime.cpp \
//            src/stage_runtime.cpp -o test_stage_runtime
//
// PROTOTYPE: not compiled here (no DPC++ compiler / Arc B70). Host C++20 only.
//
// —— 外鄉人 (Orca), item 60.

#include "stage_runtime.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace xpu_te_vae_stage;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::cerr << "FAIL: " << msg << "  (line " << __LINE__   \
                      << ")\n";                                       \
            ++g_fail;                                                 \
        } else {                                                      \
            ++g_pass;                                                 \
        }                                                             \
    } while (0)

// ---------------------------------------------------------------------------
// dtype_size / tensor_nbytes
// ---------------------------------------------------------------------------

static void test_dtype_size() {
    std::printf("== dtype_size / tensor_nbytes ==\n");
    CHECK(dtype_size(DType::F32) == 4, "dtype_size F32 == 4");
    CHECK(dtype_size(DType::F16) == 2, "dtype_size F16 == 2");
    CHECK(dtype_size(DType::BF16) == 2, "dtype_size BF16 == 2");
    CHECK(dtype_size(DType::F64) == 8, "dtype_size F64 == 8");
    CHECK(dtype_size(DType::I8) == 1, "dtype_size I8 == 1");
    CHECK(dtype_size(DType::U8) == 1, "dtype_size U8 == 1");

    WeightTensor w;
    w.shape = {3, 4};
    w.dtype = DType::F32;
    CHECK(tensor_nbytes(w) == 3 * 4 * 4, "tensor_nbytes [3,4] f32 == 48");

    w.shape = {2, 3};
    w.dtype = DType::I8;
    CHECK(tensor_nbytes(w) == 2 * 3 * 1, "tensor_nbytes [2,3] i8 == 6");

    w.shape = {-1, 4};
    w.dtype = DType::F32;
    CHECK(tensor_nbytes(w) == 0, "tensor_nbytes negative dim == 0");
}

// ---------------------------------------------------------------------------
// StageContext sub-allocator
// ---------------------------------------------------------------------------

static void test_stage_context() {
    std::printf("== StageContext sub-allocator ==\n");

    uint8_t buf[1024];
    StageContext ctx(buf, sizeof(buf));

    CHECK(ctx.used() == 0, "fresh ctx used == 0");
    CHECK(ctx.remaining() == sizeof(buf), "fresh ctx remaining == total");
    CHECK(ctx.total() == sizeof(buf), "fresh ctx total == 1024");

    // First alloc: 100 bytes -> aligned to 256
    uint8_t* p1 = ctx.alloc_weights(100);
    CHECK(p1 != nullptr, "alloc_weights(100) non-null");
    CHECK(p1 == buf, "alloc_weights(100) returns base");
    CHECK(ctx.used() == 256, "after alloc(100) used == 256 (aligned)");

    // Second alloc: 300 bytes -> aligned to 512, offset 256+512=768
    uint8_t* p2 = ctx.alloc_weights(300);
    CHECK(p2 != nullptr, "alloc_weights(300) non-null");
    CHECK(p2 == buf + 256, "alloc_weights(300) at offset 256");
    CHECK(ctx.used() == 768, "after alloc(300) used == 768");

    // Third alloc: 400 bytes -> aligned to 512, would need 768+512=1280 > 1024
    uint8_t* p3 = ctx.alloc_weights(400);
    CHECK(p3 == nullptr, "alloc_weights(400) returns null (OOM)");

    // alloc_activations is alias for alloc_weights (256-byte rounding).
    // 768 used, 256 left: 50 -> rounded 256 fits exactly, 300 -> 512 does not.
    uint8_t* p4 = ctx.alloc_activations(50);
    CHECK(p4 == buf + 768 && ctx.used() == 1024,
          "alloc_activations(50) fits exactly in the remaining 256");
    uint8_t* p5 = ctx.alloc_activations(300);
    CHECK(p5 == nullptr, "alloc_activations OOM returns null");
}

// ---------------------------------------------------------------------------
// PinnedStaging
// ---------------------------------------------------------------------------

static void test_pinned_staging() {
    std::printf("== PinnedStaging ==\n");

    sycl::queue q;
    PinnedStaging ps;

    // init with 0 bytes should still work (malloc_host(0) -> nullptr per stub)
    std::string err;
    CHECK(ps.init(q, 64, &err), "PinnedStaging init(64) ok");
    CHECK(ps.size() == 64, "PinnedStaging size == 64");
    CHECK(ps.host_ptr() != nullptr, "PinnedStaging host_ptr non-null");

    // h2d copy
    uint8_t dev_buf[64];
    uint8_t host_src[64];
    std::memset(host_src, 0xAB, 64);
    CHECK(ps.h2d(q, dev_buf, host_src, 64, &err), "PinnedStaging h2d ok");
    CHECK(std::memcmp(dev_buf, host_src, 64) == 0, "h2d copies data correctly");

    // h2d too large -> fail
    CHECK(!ps.h2d(q, dev_buf, host_src, 128, &err), "h2d(128) on size-64 staging fails");

    // release
    ps.release(q);
    CHECK(ps.host_ptr() == nullptr, "after release host_ptr == nullptr");
    CHECK(ps.size() == 0, "after release size == 0");

    // re-init after release
    CHECK(ps.init(q, 256, &err), "re-init after release ok");
    ps.release(q);
}

// ---------------------------------------------------------------------------
// stage_weights
// ---------------------------------------------------------------------------

static void test_stage_weights() {
    std::printf("== stage_weights ==\n");

    uint8_t dev_buf[4096];
    sycl::queue q;
    std::string err;

    // Null buffer
    std::vector<WeightTensor> empty;
    CHECK(!stage_weights(q, nullptr, 4096, empty, &err),
          "stage_weights null buffer fails");
    CHECK(!stage_weights(q, dev_buf, 0, empty, &err),
          "stage_weights zero bytes fails");

    // Single weight tensor
    WeightTensor w1;
    w1.host_ptr = (const uint8_t*)"\x01\x02\x03\x04";
    w1.shape = {4};
    w1.dtype = DType::U8;
    w1.name = "w1";

    std::vector<WeightTensor> weights = { w1 };
    CHECK(stage_weights(q, dev_buf, 4096, weights, &err), "stage_weights single ok");
    CHECK(weights[0].dev_ptr != nullptr, "dev_ptr set after stage");
    CHECK(std::memcmp(weights[0].dev_ptr, w1.host_ptr, 4) == 0, "dev_ptr data matches host");

    // Null host pointer
    WeightTensor w2;
    w2.host_ptr = nullptr;
    w2.shape = {4};
    w2.dtype = DType::U8;
    w2.name = "w2";
    std::vector<WeightTensor> weights2 = { w2 };
    CHECK(!stage_weights(q, dev_buf, 4096, weights2, &err),
          "stage_weights null host_ptr fails");

    // OOM: weight too big for buffer
    WeightTensor w3;
    static uint8_t big_host[8192];
    w3.host_ptr = big_host;
    w3.shape = {8192};
    w3.dtype = DType::U8;
    w3.name = "w3_big";
    std::vector<WeightTensor> weights3 = { w3 };
    CHECK(!stage_weights(q, dev_buf, 4096, weights3, &err),
          "stage_weights OOM fails");
}

// ---------------------------------------------------------------------------
// stage_qwen3vl_encoder — config validation + null buffer
// ---------------------------------------------------------------------------

static void test_stage_qwen3vl_encoder() {
    std::printf("== stage_qwen3vl_encoder (validation) ==\n");

    uint8_t dev_buf[65536];
    sycl::queue q;
    std::string err;

    Qwen3VLConfig cfg;
    cfg.vocab_size = 32000;
    cfg.hidden_size = 2048;
    cfg.num_hidden_layers = 2;
    cfg.head_dim = 128;
    cfg.q_dim = 2048;
    cfg.kv_dim = 512;
    cfg.intermediate_size = 8192;
    cfg.max_seq_len = 128;

    const __hip_bfloat16* embed = nullptr;
    std::vector<const __hip_bfloat16*> ln_w(2, nullptr);
    std::vector<const __hip_bfloat16*> qn_w(2, nullptr);
    std::vector<const __hip_bfloat16*> kn_w(2, nullptr);
    std::vector<const int8_t*> qw(2, nullptr);
    std::vector<const float*> qs(2, nullptr);

    Qwen3VLWeightViews wv;
    Qwen3VLActViews av;

    // Null device buffer
    CHECK(!stage_qwen3vl_encoder(q, nullptr, 65536, cfg, embed, ln_w, ln_w, qn_w,
                                 kn_w, qw, qs, qw, qs, qw, qs, qw, qs, qw, qs,
                                 qw, qs, qw, qs, wv, av, &err),
          "stage_qwen3vl null buffer fails");

    // Invalid config (num_hidden_layers == 0)
    Qwen3VLConfig bad = cfg;
    bad.num_hidden_layers = 0;
    CHECK(!stage_qwen3vl_encoder(q, dev_buf, 65536, bad, embed, ln_w, ln_w, qn_w,
                                 kn_w, qw, qs, qw, qs, qw, qs, qw, qs, qw, qs,
                                 qw, qs, qw, qs, wv, av, &err),
          "stage_qwen3vl invalid layers fails");
}

// ---------------------------------------------------------------------------
// stage_video_vae_encoder — config validation + null buffer
// ---------------------------------------------------------------------------

static void test_stage_video_vae_encoder() {
    std::printf("== stage_video_vae_encoder (validation) ==\n");

    uint8_t dev_buf[65536];
    sycl::queue q;
    std::string err;

    EncoderSchema schema;
    schema.in_channels = 3;
    schema.base_channels = 128;
    schema.out_channels = 3;
    schema.moments_channels = 48;
    schema.z_channels = 24;
    schema.num_levels = 2;
    schema.level_max_blk = {1, 1};
    schema.space_down = {2, 2};
    schema.time_down = {1, 1};
    schema.z_channels = 24;

    std::vector<const float*> n1w(32, nullptr), n1b(32, nullptr);
    std::vector<const float*> n2w(32, nullptr), n2b(32, nullptr);
    std::vector<const float*> c1w(32, nullptr), c1b(32, nullptr);
    std::vector<const float*> c2w(32, nullptr), c2b(32, nullptr);
    std::vector<const float*> nw(32, nullptr), nb(32, nullptr);

    VideoVaeWeightViews wv;

    // Null device buffer
    CHECK(!stage_video_vae_encoder(q, nullptr, 65536, schema,
                                   nullptr, nullptr, n1w, n1b, n2w, n2b,
                                   c1w, c1b, c2w, c2b, nw, nb,
                                   nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr,
                                   wv, &err),
          "stage_video_vae_enc null buffer fails");

    // Null conv_in_w (required)
    CHECK(!stage_video_vae_encoder(q, dev_buf, 65536, schema,
                                   nullptr, nullptr, n1w, n1b, n2w, n2b,
                                   c1w, c1b, c2w, c2b, nw, nb,
                                   nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr,
                                   wv, &err),
          "stage_video_vae_enc null conv_in_w fails");
}

// ---------------------------------------------------------------------------
// stage_audio_vae — config validation + null buffer
// ---------------------------------------------------------------------------

static void test_stage_audio_vae() {
    std::printf("== stage_audio_vae (validation) ==\n");

    uint8_t dev_buf[65536];
    sycl::queue q;
    std::string err;

    AudioVaeConfig cfg;
    cfg.latent_channels = 32;
    cfg.latent_dim = 2048;
    cfg.upsample_initial_ch = 1024;
    cfg.num_upsamples = 2;
    cfg.num_kernels = 2;
    cfg.upsample_kernel_sizes = {7, 7};
    cfg.stage_channels = {512, 256};
    cfg.resblock_kernel_sizes = {7, 7};

    std::vector<const float*> up_w(2, nullptr);
    std::vector<const float*> up_b(2, nullptr);
    std::vector<std::vector<const float*>> rc1w(2), rc1b(2), rc2w(2), rc2b(2);
    std::vector<const float*> uf(2, nullptr), df(2, nullptr);

    AudioVaeWeightViews wv;

    // Null device buffer
    CHECK(!stage_audio_vae(q, nullptr, 65536, cfg,
                           nullptr, nullptr, nullptr, nullptr,
                           up_w, up_b, rc1w, rc1b, rc2w, rc2b, uf, df,
                           wv, &err),
          "stage_audio_vae null buffer fails");

    // Invalid config (num_upsamples == 0)
    AudioVaeConfig bad = cfg;
    bad.num_upsamples = 0;
    CHECK(!stage_audio_vae(q, dev_buf, 65536, bad,
                           nullptr, nullptr, nullptr, nullptr,
                           up_w, up_b, rc1w, rc1b, rc2w, rc2b, uf, df,
                           wv, &err),
          "stage_audio_vae invalid upsamples fails");
}

// ---------------------------------------------------------------------------
// stage_video_vae_decoder — config validation + null buffer
// ---------------------------------------------------------------------------

static void test_stage_video_vae_decoder() {
    std::printf("== stage_video_vae_decoder (validation) ==\n");

    uint8_t dev_buf[65536];
    sycl::queue q;
    std::string err;

    VideoVaeDecoderConfig cfg;
    cfg.z_channels = 24;
    cfg.out_channels = 3;
    cfg.decoder_dim = 3072;
    cfg.decoder_layers = 2;
    cfg.decoder_ffn_inner = 4096;

    std::vector<const float*> n1w(2, nullptr);
    std::vector<const float*> qkvw(2, nullptr), qkvb(2, nullptr);
    std::vector<const float*> outw(2, nullptr), outb(2, nullptr);
    std::vector<const float*> ffn1w(2, nullptr), ffn1b(2, nullptr);
    std::vector<const float*> ffn2w(2, nullptr), ffn2b(2, nullptr);

    VideoVaeDecoderWeightViews wv;

    // Null device buffer
    CHECK(!stage_video_vae_decoder(q, nullptr, 65536, cfg,
                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                   n1w, qkvw, qkvb, outw, outb,
                                   ffn1w, ffn1b, ffn2w, ffn2b,
                                   nullptr, nullptr, nullptr, nullptr,
                                   wv, &err),
          "stage_video_vae_dec null buffer fails");

    // Null post_quant_conv_w (required)
    CHECK(!stage_video_vae_decoder(q, dev_buf, 65536, cfg,
                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                   n1w, qkvw, qkvb, outw, outb,
                                   ffn1w, ffn1b, ffn2w, ffn2b,
                                   nullptr, nullptr, nullptr, nullptr,
                                   wv, &err),
          "stage_video_vae_dec null post_quant_conv_w fails");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main() {
    test_dtype_size();
    test_stage_context();
    test_pinned_staging();
    test_stage_weights();
    test_stage_qwen3vl_encoder();
    test_stage_video_vae_encoder();
    test_stage_audio_vae();
    test_stage_video_vae_decoder();

    std::printf("\n== Results: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
