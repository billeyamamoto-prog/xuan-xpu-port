// Phase-79 CPU parity: fused RNE bf16_round + p10_dense_rope_out_f32
// arithmetic (helper bodies verbatim from p79 dit_perf_opt.cpp) vs the
// validated dense phase-13d SYCL formula (p5_dit_run.cpp
// launch_qk_rmsnorm_rope_chunked: buf2[d]=bf16(buf[d]*rstd*nw[d]);
// c=bf16(cos); sn=bf16(sin); p0=bf16(x0*c); p1=bf16(x1*c);
// head[j]=bf16(p0+x1*(-sn)); head[j+half]=bf16(p1+x0*sn);
// head[d>=rot]=buf2[d]).  Pure host, no GPU.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

// ---- verbatim p79 helper (RNE, dit_perf_opt.cpp) --------------------------
static inline float bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0xFFu) return v;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
static inline float bf16_round_half_up(float v) {   // p78 variant
    uint32_t bits; std::memcpy(&bits, &v, 4);
    bits = (bits + 0x00008000u) & 0xFFFF0000u;
    float r; std::memcpy(&r, &bits, 4); return r;
}
// RNE f32 -> bf16 bits (the SYCL ext::oneapi::bfloat16 conversion)
static inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t b; std::memcpy(&b, &v, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)((b >> 16) | ((b & 0xFFFFu) ? 1u : 0u));
    b += 0x7FFFu + ((b >> 16) & 1u); b &= 0xFFFF0000u;
    return (uint16_t)(b >> 16);
}
static inline float bf16_bits_to_f32(uint16_t u) { uint32_t b = (uint32_t)u << 16; float f; std::memcpy(&f, &b, 4); return f; }
static inline uint16_t f32_to_f16_bits(float v) {  // IEEE binary16 RNE (host model)
    uint32_t b; std::memcpy(&b, &v, 4);
    const uint32_t s = (b >> 31) & 1u, e = (b >> 23) & 0xFFu, m = b & 0x7FFFFFu;
    if (e == 0xFF) return (uint16_t)((s << 15) | 0x7C00u | (m ? 0x200u : 0u));
    int ne = (int)e - 127 + 15;
    if (ne >= 31) return (uint16_t)((s << 15) | 0x7C00u);
    if (ne <= 0) { uint32_t mm = m | 0x800000u; int sh = 13 + (1 - ne);
        uint32_t r = mm >> sh; uint32_t rem = mm & ((1u << sh) - 1); uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t)((s << 15) | r); }
    uint32_t mm = m >> 13; uint32_t rem = m & 0x1FFFu; uint32_t half = 0x1000u;
    if (rem > half || (rem == half && (mm & 1))) { ++mm; if (mm == 0x800u) { mm = 0; ++ne; } }
    return (uint16_t)((s << 15) | ((uint32_t)ne << 10) | mm);
}
int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    long long mism = 0, n = 0, tie_mism = 0, tie_n = 0;
    for (int i = 0; i < 4000000; ++i) {
        float v = nd(rng);
        uint32_t b = f32_to_bf16_bits(v);
        float rv = bf16_round(v); uint32_t f; std::memcpy(&f, &rv, 4);
        if ((f >> 16) != b) ++mism;
        ++n;
    }
    for (int i = 0; i < 2000000; ++i) {
        uint32_t b = ((uint32_t)(rng() & 0xFFFFu) << 16) | 0x8000u;
        if ((b & 0x7F800000u) == 0x7F800000u) continue;
        float v; std::memcpy(&v, &b, 4);
        uint32_t d = f32_to_bf16_bits(v);
        float r = bf16_round(v); uint32_t fr; std::memcpy(&fr, &r, 4);
        if ((fr >> 16) != d) ++tie_mism;
        ++tie_n;
    }
    printf("bf16_round(RNE) vs RNE cast: random n=%lld mismatch=%lld | ties n=%lld mismatch=%lld\n", n, mism, tie_n, tie_mism);
    {
        uint32_t a0, ai, an, az, a_nz, anan; float t;
        t = bf16_round(0.0f); std::memcpy(&a0, &t, 4);
        t = bf16_round(INFINITY); std::memcpy(&ai, &t, 4);
        float nanv = nanf(""); std::memcpy(&anan, &nanv, 4);
        t = bf16_round(nanv); std::memcpy(&an, &t, 4);
        t = bf16_round(-0.0f); std::memcpy(&az, &t, 4);
        t = bf16_round(1e-40f); std::memcpy(&a_nz, &t, 4);
        printf("edge: +0 -> %08x  -0 -> %08x  inf -> %08x (same=%d)  nan -> %08x (same=%d)  subnormal 1e-40 -> %08x\n",
               a0, az, ai, ai == 0x7f800000u, an, an == anan, a_nz);
    }
    // ---- rope arithmetic over random rows (qkv rows ~ N(0, 8) as in the
    //      validated model's qkv GEMM output distribution) ----------------
    const int D = 128, HALF = 48, ROT = 96;
    long long km79 = 0, km78 = 0, kn = 0;
    double num79 = 0, num78 = 0, den = 0;
    std::vector<float> qn(D), knw(D);
    for (int d = 0; d < D; ++d) { qn[d] = nd(rng); knw[d] = 1.0f + 0.1f * nd(rng); }
    std::normal_distribution<float> nd2(0.0f, 8.0f);
    for (int r = 0; r < 4000; ++r) {
        float kraw[128];
        for (int d = 0; d < D; ++d) kraw[d] = nd2(rng);
        double ksq = 0;
        for (int d = 0; d < D; ++d) ksq += (double)kraw[d] * kraw[d];
        float k_inv = (float)(1.0 / std::sqrt(ksq / D + 1e-5));
        float cs[48], sn_[48];
        for (int j = 0; j < HALF; ++j) { float th = 0.01f * (r * 48 + j); cs[j] = std::cos(th); sn_[j] = std::sin(th); }
        // ---- dense reference kernel body (p5_dit_run.cpp) ----
        float buf[128];
        for (int d = 0; d < D; ++d) buf[d] = bf16_bits_to_f32(f32_to_bf16_bits((float)kraw[d] * k_inv * (float)knw[d]));
        uint16_t dk[128];
        for (int d = 0; d < D; ++d) dk[d] = f32_to_bf16_bits(buf[d]);
        for (int j = 0; j < HALF; ++j) {
            float c = bf16_bits_to_f32(f32_to_bf16_bits(cs[j]));
            float sn = bf16_bits_to_f32(f32_to_bf16_bits(sn_[j]));
            float x0 = buf[j], x1 = buf[j + HALF];
            float p0 = bf16_bits_to_f32(f32_to_bf16_bits(x0 * c));
            float p1 = bf16_bits_to_f32(f32_to_bf16_bits(x1 * c));
            dk[j] = f32_to_bf16_bits(p0 + x1 * (-sn));
            dk[j + HALF] = f32_to_bf16_bits(p1 + x0 * sn);
        }
        // ---- fused p79 (bf16_round RNE, shared helper order) ----
        uint16_t fk[128];
        for (int d = 0; d < D; ++d) {
            float kv = bf16_round(kraw[d] * k_inv * knw[d]);
            if (d < HALF) {
                float c = bf16_round(cs[d]), sn = bf16_round(sn_[d]);
                float k1 = bf16_round(kraw[d + HALF] * k_inv * knw[d + HALF]);
                float kp0 = bf16_round(kv * c), kp1 = bf16_round(k1 * c);
                float ko = bf16_round(kp0 + k1 * (-sn));
                float ko2 = bf16_round(kp1 + kv * sn);
                fk[d] = f32_to_bf16_bits(ko); fk[d + HALF] = f32_to_bf16_bits(ko2);
            } else if (d >= ROT) fk[d] = f32_to_bf16_bits(kv);
        }
        // ---- fused p78 (half-up, for comparison) ----
        uint16_t hk[128];
        for (int d = 0; d < D; ++d) {
            float kv = bf16_round_half_up(kraw[d] * k_inv * knw[d]);
            if (d < HALF) {
                float c = bf16_round_half_up(cs[d]), sn = bf16_round_half_up(sn_[d]);
                float k1 = bf16_round_half_up(kraw[d + HALF] * k_inv * knw[d + HALF]);
                float kp0 = bf16_round_half_up(kv * c), kp1 = bf16_round_half_up(k1 * c);
                float ko = bf16_round_half_up(kp0 + k1 * (-sn));
                float ko2 = bf16_round_half_up(kp1 + kv * sn);
                hk[d] = f32_to_bf16_bits(ko); hk[d + HALF] = f32_to_bf16_bits(ko2);
            } else if (d >= ROT) hk[d] = f32_to_bf16_bits(kv);
        }
        for (int d = 0; d < D; ++d) {
            uint16_t df = f32_to_f16_bits(bf16_bits_to_f32(dk[d]));
            uint16_t ff = f32_to_f16_bits(bf16_bits_to_f32(fk[d]));
            uint16_t hf = f32_to_f16_bits(bf16_bits_to_f32(hk[d]));
            if (df != ff) ++km79;
            if (df != hf) ++km78;
            double fa = bf16_bits_to_f32(fk[d]), fb = bf16_bits_to_f32(dk[d]);
            double dd = fa - fb; num79 += dd * dd; den += fb * fb;
            double ha = bf16_bits_to_f32(hk[d]); double hd = ha - fb; num78 += hd * hd;
            ++kn;
        }
    }
    printf("rope k (f16-store domain, n=%lld): p79 RNE mismatch=%lld relL2=%.6e | p78 half-up mismatch=%lld relL2=%.6e\n",
           kn, km79, std::sqrt(num79 / den), km78, std::sqrt(num78 / den));
    // V path: (f16)(float)bf16_round(vrow*vscale) vs dense (f16)(float)(bf16)(vrow*vscale)
    long long vm79 = 0, vm78 = 0;
    for (int i = 0; i < 1000000; ++i) {
        float v = nd2(rng) * 1.0e-2f;  // v pre-scale ~ small
        float vs = 1.0f / 4096.0f;
        uint16_t d = f32_to_f16_bits(bf16_bits_to_f32(f32_to_bf16_bits(v * vs)));
        uint16_t f = f32_to_f16_bits(bf16_round(v * vs));
        uint16_t h = f32_to_f16_bits(bf16_round_half_up(v * vs));
        if (d != f) ++vm79;
        if (d != h) ++vm78;
    }
    printf("V path 1e6: p79 RNE mismatch=%lld | p78 half-up mismatch=%lld\n", vm79, vm78);
    return 0;
}
