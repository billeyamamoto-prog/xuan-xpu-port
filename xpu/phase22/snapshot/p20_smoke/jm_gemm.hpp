// jm_gemm.hpp — GPU smoke (phase 20): joint_matrix (XMX) bf16 GEMM helpers.
// Uses the oneAPI 2026.2 joint_matrix API (sycl/ext/oneapi/matrix/matrix.hpp):
// 16x16x16 bf16 A/B tiles, f32 accumulator (layout::dynamic), cooperative
// joint_matrix_load / joint_matrix_mad / joint_matrix_store into a f32
// scratch tile, then a scalar epilogue (per-column scale, optional bf16 bias)
// and bf16 RNE store to C[M,N].
//   A: bf16 bits [M,K];  W: bf16 bits [N,K]  (W is the weight, C = A * W^T)
//   M,N,K multiples of 16 and <= 64 for the smoke.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace p20 {

using namespace sycl;
using namespace sycl::ext::oneapi::experimental;
using jm_bf = sycl::ext::oneapi::bfloat16;

struct JMResult {
    bool ok = false;
    int64_t work_items = 0;
    char err[256] = {0};
};

inline float jm_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint16_t jm_f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u))
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// C[M,N] = bf16_rne( (A[M,K] @ W[N,K]^T) * col_scale[n] + bias[n] )
// bias_bits / col_scale may be nullptr.  scratch must hold >= M*N floats
// (device memory, f32); it receives the raw XMX accumulator tiles.
inline JMResult gemm_bf16_nt_jm(queue& q,
                                const uint16_t* A_bits, const uint16_t* W_bits,
                                const uint16_t* bias_bits, const float* col_scale,
                                uint16_t* C_bits, float* scratch_f32,
                                int32_t M, int32_t N, int32_t K) {
    JMResult r;
    if (!A_bits || !W_bits || !C_bits || !scratch_f32 || M <= 0 || N <= 0 || K <= 0 ||
        (M % 16) || (N % 16) || (K % 16) || M > 64 || N > 64 || K > 64) {
        std::snprintf(r.err, sizeof(r.err), "bad args / shape not (multiple of 16, <=64)");
        return r;
    }
    const int64_t tiles = static_cast<int64_t>(M / 16) * (N / 16);
    if (tiles > 98304) { std::snprintf(r.err, sizeof(r.err), "tile cap"); return r; }
    const auto* A = reinterpret_cast<const jm_bf*>(A_bits);
    const auto* W = reinterpret_cast<const jm_bf*>(W_bits);
    try {
        // Stage 1: XMX tiles -> scratch f32 [M,N] (row-major, stride N).
        q.submit([&](handler& h) {
            h.parallel_for(nd_range<1>(range<1>(static_cast<size_t>(tiles) * 16),
                                        range<1>(16)),
                [=](nd_item<1> it) {
                    const sub_group sg = it.get_sub_group();
                    const int64_t tile = static_cast<int64_t>(it.get_group(0));
                    const int32_t tm = static_cast<int32_t>(tile / (N / 16));
                    const int32_t tn = static_cast<int32_t>(tile % (N / 16));
                    matrix::joint_matrix<sub_group, jm_bf, matrix::use::a, 16, 16,
                                         matrix::layout::row_major> a;
                    matrix::joint_matrix<sub_group, jm_bf, matrix::use::b, 16, 16,
                                         matrix::layout::row_major> b;
                    matrix::joint_matrix<sub_group, float, matrix::use::accumulator, 16, 16,
                                         matrix::layout::dynamic> acc;
                    matrix::joint_matrix_fill(sg, acc, 0.0f);
                    for (int32_t k0 = 0; k0 < K; k0 += 16) {
                        const jm_bf* ap = A + static_cast<size_t>(tm * 16) * K + k0;
                        matrix::joint_matrix_load(sg, a,
                            sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(ap),
                            static_cast<size_t>(K));
                        // B[k][j] = W[tn*16+j][k0+k]: W tile rows are the N
                        // dimension, so load the W tile as row-major [16,16] at
                        // row tn*16, col k0 (stride K) and treat it as B^T.
                        const jm_bf* bp = W + static_cast<size_t>(tn * 16) * K + k0;
                        matrix::joint_matrix_load(sg, b,
                            sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(bp),
                            static_cast<size_t>(K));
                        matrix::joint_matrix_mad(sg, acc, a, b, acc);
                    }
                    // Store the f32 accumulator tile into scratch at tile offset.
                    float* sp = scratch_f32 + static_cast<size_t>(tm * 16) * N + tn * 16;
                    matrix::joint_matrix_store(sg, acc,
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                  sycl::access::decorated::no>(sp),
                        static_cast<size_t>(N), matrix::layout::row_major);
                });
        }).wait();

        // Stage 2: epilogue (scale, optional bias, bf16 RNE cast) 1 work-item/elem.
        const int64_t elems = static_cast<int64_t>(M) * N;
        q.submit([&](handler& h) {
            h.parallel_for(range<1>(static_cast<size_t>(elems)), [=](id<1> idx) {
                const int64_t g = static_cast<int64_t>(idx[0]);
                const int32_t n = static_cast<int32_t>(g % N);
                float v = scratch_f32[g];
                if (col_scale) v *= col_scale[n];
                if (bias_bits) v += jm_bf16_to_f32(bias_bits[n]);
                C_bits[g] = jm_f32_to_bf16_bits(v);
            });
        }).wait();
        r.ok = true;
        r.work_items = tiles * 16;
    } catch (const std::exception& e) {
        std::snprintf(r.err, sizeof(r.err), "sycl exception: %s", e.what());
    }
    return r;
}

}  // namespace p20
