// test_cross_attn_grounding.cpp — host C++20 unit test driver for
// xpu-cross-attn-grounding.
//
// Exercises: configure/plan_device_bytes/stage/cross_attend/kv cache with
// synthetic data. Compiles with g++ -std=c++20; no GPU/DPC++ needed.
//
// Original code, Apache-2.0, derivative of xuan's attention design.
//
// NOT compiled here (no compiler / B70 in this environment).
#include "../include/cross_attn_grounding_xpu.hpp"
#include "../src/sycl_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace xpu_cross_attn_grounding;
using namespace xpu_cross_attn_grounding::kernels;

static sycl::queue q_local;  // phase 17: queue& cannot bind to a temporary
static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// Host reference cross-attention (online softmax) for relL2 validation
// ---------------------------------------------------------------------------
static void ref_cross_attention(const float* q, const float* k, const float* v,
                                float* out,
                                int32_t S, int32_t S_ref, int32_t D,
                                int32_t num_heads, int32_t head_dim,
                                float attn_scale) {
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int32_t s = 0; s < S; ++s) {
        for (int32_t h = 0; h < num_heads; ++h) {
            const float* q_row = q + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
            // Pass 1: m, d
            float m = -INFINITY, d = 0.0f;
            for (int32_t sr = 0; sr < S_ref; ++sr) {
                const float* k_row = k + static_cast<size_t>(sr) * num_heads * head_dim + h * head_dim;
                float qk = 0.0f;
                for (int32_t dd = 0; dd < head_dim; ++dd) qk += q_row[dd] * k_row[dd];
                qk *= attn_scale;
                float mn = fmaxf(m, qk);
                d = d * expf(m - mn) + expf(qk - mn);
                m = mn;
            }
            float d_inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            // Pass 2: weighted sum
            float* out_row = out + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
            for (int32_t dd = 0; dd < head_dim; ++dd) {
                float acc = 0.0f;
                for (int32_t sr = 0; sr < S_ref; ++sr) {
                    const float* k_row = k + static_cast<size_t>(sr) * num_heads * head_dim + h * head_dim;
                    const float* v_row = v + static_cast<size_t>(sr) * num_heads * head_dim + h * head_dim;
                    float qk = 0.0f;
                    for (int32_t d2 = 0; d2 < head_dim; ++d2) qk += q_row[d2] * k_row[d2];
                    qk *= attn_scale;
                    float w = expf(qk - m) * d_inv;
                    acc += w * v_row[dd];
                }
                out_row[dd] = acc;
            }
        }
    }
}

static float rel_l2(const float* a, const float* b, size_t n) {
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += static_cast<double>(a[i]) * a[i];
        sb += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    }
    return sa > 0.0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
}

// ---------------------------------------------------------------------------
// 1. configure / plan_device_bytes
// ---------------------------------------------------------------------------
static void test_configure_plan() {
    section("configure / plan_device_bytes");
    std::string err;
    CrossAttnGroundingXpu ca;
    CrossAttnConfig cfg;
    cfg.hidden_size = 2048; cfg.ref_hidden_size = 2048;
    cfg.num_heads = 32; cfg.head_dim = 64;
    cfg.max_seq_len = 4096; cfg.max_ref_len = 1024;
    bool ok = ca.configure(cfg, &err);
    check(ok && err.empty(), "configure valid config");
    check(ca.is_configured(), "is_configured");
    if (!ok) return;

    size_t bytes = ca.plan_device_bytes(4096, 1024);
    check(bytes > 0, "plan_device_bytes > 0");
    // Expected: out [4096*2048*4] + cached_k [1024*2048*4] + cached_v [1024*2048*4]
    size_t expected = (static_cast<size_t>(4096) * 2048 * 4 +
                       static_cast<size_t>(1024) * 2048 * 4 +
                       static_cast<size_t>(1024) * 2048 * 4);
    check(bytes >= expected, "plan_device_bytes covers output + KV cache");
    std::printf("  plan_device_bytes=%zu expected≈%zu\n", bytes, expected);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. configure rejects invalid dims
// ---------------------------------------------------------------------------
static void test_configure_rejects() {
    section("configure rejects invalid dims");
    std::string err;
    CrossAttnGroundingXpu ca;
    CrossAttnConfig cfg;
    cfg.hidden_size = 2048; cfg.ref_hidden_size = 2048;
    cfg.num_heads = 32; cfg.head_dim = 64; // 32*64=2048 OK
    cfg.num_heads = 30; // 30*64=1920 != 2048 -> reject
    bool ok = ca.configure(cfg, &err);
    check(!ok && !err.empty(), "rejects num_heads*head_dim != hidden_size");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. cross_attend vs host reference (relL2)
// ---------------------------------------------------------------------------
static void test_cross_attend_relL2() {
    section("cross_attend vs host reference");
    std::string err;
    CrossAttnGroundingXpu ca;
    CrossAttnConfig cfg;
    cfg.hidden_size = 128; cfg.ref_hidden_size = 128;
    cfg.num_heads = 4; cfg.head_dim = 32; // 4*32=128
    cfg.max_seq_len = 64; cfg.max_ref_len = 32;
    bool ok = ca.configure(cfg, &err);
    check(ok && err.empty(), "configure for relL2 test");
    if (!ok) return;

    int32_t S = 16, S_ref = 8, D = 128, nh = 4, hd = 32;
    size_t q_nel = static_cast<size_t>(S) * D;
    size_t kv_nel = static_cast<size_t>(S_ref) * D;
    size_t out_nel = static_cast<size_t>(S) * D;

    std::vector<float> q(q_nel), k(kv_nel), v(kv_nel), out_sycl(out_nel), out_ref(out_nel);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);

    // Stage with enough buffer
    size_t need = ca.plan_device_bytes(S, S_ref);
    std::vector<uint8_t> buf(need);
    ok = ca.stage(q_local, buf.data(), buf.size(), &err);
    check(ok && err.empty(), "stage device buffer");
    if (!ok) return;

    // SYCL cross-attend
    ok = ca.cross_attend(q.data(), k.data(), v.data(), out_sycl.data(), S, S_ref, &err);
    check(ok && err.empty(), "cross_attend runs");
    if (!ok) return;

    // Host reference
    ref_cross_attention(q.data(), k.data(), v.data(), out_ref.data(),
                        S, S_ref, D, nh, hd, 0.0f);

    float rl2 = rel_l2(out_ref.data(), out_sycl.data(), out_nel);
    std::printf("  cross_attend relL2 = %.6e\n", rl2);
    check(rl2 < 1e-4f, "cross_attend relL2 < 1e-4 vs host reference");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. KV cache store
// ---------------------------------------------------------------------------
static void test_kv_cache() {
    section("KV cache store");
    std::string err;
    CrossAttnGroundingXpu ca;
    CrossAttnConfig cfg;
    cfg.hidden_size = 128; cfg.ref_hidden_size = 128;
    cfg.num_heads = 4; cfg.head_dim = 32;
    cfg.max_seq_len = 64; cfg.max_ref_len = 32;
    cfg.share_kv_with_self_attn = true;
    bool ok = ca.configure(cfg, &err);
    check(ok && err.empty(), "configure with share_kv");
    if (!ok) return;

    int32_t S_ref = 8, D = 128;
    size_t kv_nel = static_cast<size_t>(S_ref) * D;
    std::vector<float> k(kv_nel), v(kv_nel), ck(kv_nel), cv(kv_nel);
    std::mt19937 rng(456);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);

    size_t need = ca.plan_device_bytes(64, S_ref);
    std::vector<uint8_t> buf(need);
    ok = ca.stage(q_local, buf.data(), buf.size(), &err);
    check(ok && err.empty(), "stage for KV cache");
    if (!ok) return;

    float* ck_dev = nullptr;
    float* cv_dev = nullptr;
    ok = ca.cache_kv_for_self_attn(k.data(), v.data(), S_ref, &ck_dev, &cv_dev, &err);
    check(ok && err.empty(), "cache_kv_for_self_attn runs");
    if (!ok) return;

    // Verify cached values match source (on host, pointers are host-accessible)
    // phase 19: compare through the returned cached pointers (ck_dev / cv_dev);
    // the local ck/cv vectors were never written (the old test read zeros).
    bool k_match = true, v_match = true;
    for (size_t i = 0; i < kv_nel; ++i) {
        if (ck_dev[i] != k[i]) k_match = false;
        if (cv_dev[i] != v[i]) v_match = false;
    }
    (void)ck; (void)cv;
    check(k_match, "cached K matches source");
    check(v_match, "cached V matches source");
    check(ca.kv_cached(), "kv_cached() true after cache");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. release
// ---------------------------------------------------------------------------
static void test_release() {
    section("release");
    std::string err;
    CrossAttnGroundingXpu ca;
    CrossAttnConfig cfg;
    cfg.hidden_size = 128; cfg.ref_hidden_size = 128;
    cfg.num_heads = 4; cfg.head_dim = 32;
    cfg.max_seq_len = 64; cfg.max_ref_len = 32;
    bool ok = ca.configure(cfg, &err);
    check(ok, "configure");
    if (!ok) return;
    size_t need = ca.plan_device_bytes(64, 32);
    std::vector<uint8_t> buf(need);
    ok = ca.stage(q_local, buf.data(), buf.size(), &err);
    check(ok, "stage");
    ca.release();
    check(!ca.is_staged(), "not staged after release");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_configure_plan();
    test_configure_rejects();
    test_cross_attend_relL2();
    test_kv_cache();
    test_release();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
