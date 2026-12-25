// Phase 27 debug driver: dump workspace intermediates (block means, proxy,
// exact_cnt, stats) for a small shape to locate where the sparse path goes
// wrong.  ONE GPU job, in-order queue, synthetic data.
#include <sycl/sycl.hpp>
#include "attn_sparse_xpu.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace sycl;
using namespace xpu_sparse_attn;
template <typename T> struct DevBuf {
    queue* q; T* p;
    DevBuf(queue& qq, size_t n) : q(&qq) { p = (T*)malloc_device<T>(n ? n : 1, qq); }
    ~DevBuf() { if (p) free(p, *q); }
    T* data() { return p; }
};
template <typename T> static void h2d(queue& q, T* dst, const std::vector<T>& src) {
    T* pin = (T*)malloc_host<T>(src.size(), q);
    memcpy(pin, src.data(), src.size() * sizeof(T));
    q.memcpy(dst, pin, src.size() * sizeof(T)).wait(); free(pin, q);
}
template <typename T> static void d2h(queue& q, std::vector<T>& dst, const T* src) {
    T* pin = (T*)malloc_host<T>(dst.size(), q);
    q.memcpy(pin, src, dst.size() * sizeof(T)).wait();
    memcpy(dst.data(), pin, dst.size() * sizeof(T)); free(pin, q);
}
int main(int argc, char** argv) {
    int S = argc > 1 ? atoi(argv[1]) : 128, H = argc > 2 ? atoi(argv[2]) : 1, D = 128;
    float topk = argc > 3 ? atof(argv[3]) : 1.0f;
    queue q{property::queue::in_order{}};
    SparseAttnConfig cfg; cfg.D = D; cfg.topk_ratio = topk; cfg.topk_min = 0;
    cfg.topk_cap = 64; cfg.sink_kv0 = 0; cfg.sink_kv1 = 4; cfg.diagonal = true; cfg.topk_min = 4;
    int NQ = (S + 63) / 64, NK = (S + 63) / 64;
    size_t wsb = sparse_workspace_bytes(S, S, H, cfg);
    std::vector<float> qf(S * H * D), kf(S * H * D), vf(S * H * D);
    auto synth = [&](std::vector<float>& v, uint32_t seed) {
        uint32_t x = seed * 2654435761u + 12345u;
        for (size_t i = 0; i < v.size(); ++i) {
            x = x * 1664525u + 1013904223u;
            float u = (float)((x >> 8) & 0xffffff) / 16777216.0f;
            v[i] = 2.0f * u - 1.0f;
        }
    };
    synth(qf, 7); synth(kf, 8); synth(vf, 9);
    std::vector<__hip_bfloat16> qb(qf.size()), kb(kf.size()), vb(vf.size());
    for (size_t i = 0; i < qf.size(); ++i) qb[i] = __hip_bfloat16(f32_to_bf16_rne(qf[i]));
    for (size_t i = 0; i < kf.size(); ++i) kb[i] = __hip_bfloat16(f32_to_bf16_rne(kf[i]));
    for (size_t i = 0; i < vf.size(); ++i) vb[i] = __hip_bfloat16(f32_to_bf16_rne(vf[i]));
    DevBuf<__hip_bfloat16> dq(q, qb.size()), dk(q, kb.size()), dv(q, vb.size()), dout(q, S * H * D);
    DevBuf<char> dws(q, wsb);
    h2d(q, dq.data(), qb); h2d(q, dk.data(), kb); h2d(q, dv.data(), vb);
    q.memset(dout.data(), 0, S * H * D * 2).wait(); q.memset(dws.data(), 0, wsb).wait();

    launch_sparse_prep_xpu(q, dq.data(), H * D, dk.data(), H * D, dv.data(), H * D, dws.data(), wsb, S, S, H, cfg);
    q.wait();
    std::vector<char> raw(wsb);
    d2h(q, raw, dws.data());
    const float* qbm = (const float*)raw.data();
    const float* kbm = (const float*)(raw.data() + (size_t)H * NQ * D * 4);
    const uint16_t* proxy = (const uint16_t*)(raw.data() + (size_t)H * NQ * D * 4 + (size_t)H * NK * D * 4);
    printf("q_blk_mean[0..3] = %.5f %.5f %.5f %.5f\n", qbm[0], qbm[1], qbm[2], qbm[3]);
    printf("k_blk_mean[0..3] = %.5f %.5f %.5f %.5f\n", kbm[0], kbm[1], kbm[2], kbm[3]);
    for (int h = 0; h < H && h < 1; ++h)
        for (int qb2 = 0; qb2 < NQ && qb2 < 2; ++qb2) {
            printf("proxy[h%d qb%d]: ", h, qb2);
            for (int k = 0; k < NK && k < 4; ++k)
                printf("%.4f ", ordered_fp16_decode(proxy[(size_t)h * NQ * NK + qb2 * NK + k]));
            printf("\n");
        }
    for (int qb2 = 0; qb2 < NQ && qb2 < 2; ++qb2)
        for (int kb2 = 0; kb2 < NK && kb2 < 2; ++kb2) {
            float acc = 0; for (int d = 0; d < D; ++d) acc += qbm[(size_t)qb2 * D + d] * kbm[(size_t)kb2 * D + d];
            printf("expected proxy[qb%d,kb%d]=%.5f\n", qb2, kb2, acc);
        }
    float scale = 1.0f / std::sqrt((float)D);
    launch_attn_sparse_xpu(q, dq.data(), H * D, dk.data(), dv.data(), H * D, dout.data(), S, S, H, scale, cfg, dws.data(), wsb, nullptr);
    q.wait();
    std::vector<__hip_bfloat16> got(S * H * D);
    d2h(q, got, dout.data());
    double g2 = 0; size_t nz = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float v = bf16_bits_to_f32(got[i].bits);
        if (std::isfinite(v)) g2 += v * v;
        if (v != 0) ++nz;
    }
    printf("got nonzero=%zu/%zu rms=%.4e\n", nz, got.size(), std::sqrt(g2 / got.size()));
    for (size_t i = 0; i < 8; ++i) printf("got[%zu]=%.6f\n", i, bf16_bits_to_f32(got[i].bits));
    SparseAttnStats st{}; bool ok = sparse_read_stats(q, dws.data(), wsb, &st);
    printf("stats ok=%d magic=%08x xmx=%u scalar=%u slots=%u tail=%u kv=%u prep=%u\n",
           (int)ok, st.magic, st.xmx_blocks, st.scalar_blocks, st.slots_done, st.tail_blocks, st.kv_staged, st.prep_mode);
    size_t off = (size_t)H * NQ * D * 4 + (size_t)H * NK * D * 4 + (size_t)H * NQ * NK * 2 + (size_t)H * D * 4;
    off += (size_t)H * NQ * cfg.topk_cap * 2;
    std::vector<int32_t> cnt(H * NQ);
    d2h(q, cnt, reinterpret_cast<const int32_t*>(raw.data() + off));
    printf("exact_cnt: ");
    for (int i = 0; i < NQ * H && i < 8; ++i) printf("%d ", cnt[i]);
    printf("\n");
    size_t idxe = (size_t)H * NQ * D * 4 + (size_t)H * NK * D * 4 + (size_t)H * NQ * NK * 2 + (size_t)H * D * 4;
    std::vector<uint16_t> idx((size_t)H * NQ * cfg.topk_cap);
    d2h(q, idx, reinterpret_cast<const uint16_t*>(raw.data() + idxe));
    printf("exact_idx first rows: ");
    for (int i = 0; i < 16; ++i) printf("%u ", (unsigned)idx[i]);
    printf("\n");
    // scan every 4-byte word of the workspace for non-zero after the stats offset
    size_t off2 = off + (size_t)H * NQ * 4;
    for (size_t i = off2; i + 4 <= wsb; i += 4) {
        int32_t v = 0; memcpy(&v, raw.data() + i, 4);
        if (v != 0) { printf("raw nonzero at %zu: %d\n", i, v); break; }
    }
    printf("raw tail region (last 16 words): ");
    for (size_t i = wsb - 64; i + 4 <= wsb; i += 4) { int32_t v = 0; memcpy(&v, raw.data() + i, 4); printf("%d ", v); }
    printf("\n");
    return 0;
}
