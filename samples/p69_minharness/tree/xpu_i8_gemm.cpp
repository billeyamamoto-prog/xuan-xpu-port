// xuan → Intel XPU phase-2: oneDNN scaled INT8 GEMM (s8 x s8 → f32/bf16)
//
// Original code for xuan-xpu-port (not copied from omni_xpu_kernel). The API shape
// follows xuan's r9700::kernels::launch_gemm_i8_bf16 (src/kernels/gemm_i8_wmma.hip):
//   out[m,n] = (a_i8[m,:] . w_i8[n,:]) * a_scale[m] * w_scale[n] + bias[n]
//     a_i8   : [M,K] s8 row-major (plain, or xuan "tiled" is NOT accepted here; the
//              Phase-2 harness stores plain row-major quantised activations)
//     w_i8   : [N,K] s8 row-major (xuan w.qdata layout: N output channels, K inner)
//     a_scale: [M] f32 per-row activation scale (ConvRot quant output)
//     w_scale: [N] f32 per-output-channel scale, or [1] scalar
//     bias   : [N] f32 optional
//     out    : [M,N] bf16 (or f32 / f16)
//
// How it maps onto oneDNN 2026.1:
//   dnnl::matmul, src {M,K} s8 ab, wei logical {K,N} s8 **ba** (ba means physical
//   storage is [N,K] row-major = our weight layout, i.e. a transposed weight view),
//   dst {M,N} bf16/f32 ab, bias {1,N} f32.
//   primitive_attr::set_scales(DNNL_ARG_SRC, mask=(1<<0)|(1<<1), groups={1,K}, f32)
//     -> per-row activation scale (the grouped-scale API; the (1<<0),{1,1} form is
//        rejected by the XPU s8 matmul impl).
//   primitive_attr::set_scales(DNNL_ARG_WEIGHTS, mask=(1<<1), {}, f32)
//     -> per-output-channel scale; mask=0 -> scalar.
//   primitive_attr::set_fpmath_mode(dnnl::fpmath_mode::any, true)  (required for s8).
//   Optional post-op: binary_mul with a [1,N] f32 residual scale (dst*res_scale).
//   Optional bias argument (DNNL_ARG_BIAS).
// The primitive is cached by {M,K,N,dst_dt,has_bias,has_res_scale,w_scale_is_scalar,dev}.
//
// Build: standalone executable linked against oneAPI dnnl 2026.1 (libdnnl.so.3) and
// libsycl; see xpu/phase2/build_p2.sh.
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace xuan_xpu {

using DT = dnnl::memory::data_type;

struct GemmI8State {
    int64_t M = 0, K = 0, N = 0;
    int dst_dt = 2;  // 0=f32, 1=f16, 2=bf16
    bool has_bias = false;
    bool w_scale_scalar = false;
    bool has_res_scale = false;

    dnnl::engine engine = dnnl::engine(dnnl::engine::kind::gpu, 0);
    dnnl::memory::desc src_md, wei_md, dst_md, src_scale_md, wei_scale_md, bias_md,
        res_scale_md;
    dnnl::primitive_attr attr;
    dnnl::matmul::primitive_desc pd{dnnl::matmul::primitive_desc()};
    std::unique_ptr<dnnl::matmul> primitive;
    std::string impl;
};

struct Key {
    int dev;
    int64_t M, K, N;
    int dst_dt;
    bool has_bias, w_scale_scalar, has_res_scale;
    bool operator==(const Key& o) const {
        return dev == o.dev && M == o.M && K == o.K && N == o.N && dst_dt == o.dst_dt &&
               has_bias == o.has_bias && w_scale_scalar == o.w_scale_scalar &&
               has_res_scale == o.has_res_scale;
    }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        size_t s = 0;
        auto mix = [&](size_t v) { s ^= v + 0x9e3779b97f4a7c15ULL + (s << 6) + (s >> 2); };
        for (int64_t v : {k.M, k.K, k.N}) mix(std::hash<int64_t>{}(v));
        mix(std::hash<int>{}(k.dev));
        mix(std::hash<int>{}(k.dst_dt));
        mix(std::hash<bool>{}(k.has_bias));
        mix(std::hash<bool>{}(k.w_scale_scalar));
        mix(std::hash<bool>{}(k.has_res_scale));
        return s;
    }
};

static std::mutex g_mutex;
static std::unordered_map<Key, std::shared_ptr<GemmI8State>, KeyHash> g_cache;
static int64_t g_hits = 0, g_misses = 0;

static std::shared_ptr<GemmI8State> get_state(int64_t M, int64_t K, int64_t N, int dst_dt,
                                              bool has_bias, bool w_scale_scalar,
                                              bool has_res_scale, int dev, sycl::queue& q) {
    Key key{dev, M, K, N, dst_dt, has_bias, w_scale_scalar, has_res_scale};
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_cache.find(key);
    if (it != g_cache.end()) {
        ++g_hits;
        return it->second;
    }
    auto st = std::make_shared<GemmI8State>();
    st->M = M; st->K = K; st->N = N; st->dst_dt = dst_dt;
    st->has_bias = has_bias; st->w_scale_scalar = w_scale_scalar;
    st->has_res_scale = has_res_scale;
    st->engine = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());

    st->src_md = dnnl::memory::desc({M, K}, DT::s8, dnnl::memory::format_tag::ab);
    // logical [K,N]; physical [N,K] row-major because format tag "ba" is transposed ab.
    st->wei_md = dnnl::memory::desc({K, N}, DT::s8, dnnl::memory::format_tag::ba);
    DT dst_type = dst_dt == 0 ? DT::f32 : (dst_dt == 1 ? DT::f16 : DT::bf16);
    st->dst_md = dnnl::memory::desc({M, N}, dst_type, dnnl::memory::format_tag::ab);
    st->src_scale_md = dnnl::memory::desc({M}, DT::f32, dnnl::memory::format_tag::a);
    st->wei_scale_md = w_scale_scalar
        ? dnnl::memory::desc({1}, DT::f32, dnnl::memory::format_tag::a)
        : dnnl::memory::desc({N}, DT::f32, dnnl::memory::format_tag::a);
    if (has_bias)
        st->bias_md = dnnl::memory::desc({1, N}, DT::f32, dnnl::memory::format_tag::ab);
    if (has_res_scale)
        st->res_scale_md = dnnl::memory::desc({1, N}, DT::f32, dnnl::memory::format_tag::ab);

    dnnl::primitive_attr attr;
    attr.set_scales(DNNL_ARG_SRC, (1 << 0) | (1 << 1), {1, K}, DT::f32);
    if (w_scale_scalar)
        attr.set_scales(DNNL_ARG_WEIGHTS, 0, {}, DT::f32);
    else
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 1), {}, DT::f32);
    attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);
    if (has_res_scale) {
        dnnl::post_ops po;
        po.append_binary(dnnl::algorithm::binary_mul, st->res_scale_md);
        attr.set_post_ops(po);
    }
    st->attr = attr;
    st->pd = has_bias
        ? dnnl::matmul::primitive_desc(st->engine, st->src_md, st->wei_md, st->bias_md,
                                       st->dst_md, attr)
        : dnnl::matmul::primitive_desc(st->engine, st->src_md, st->wei_md, st->dst_md, attr);
    st->impl = st->pd.impl_info_str();
    st->primitive = std::make_unique<dnnl::matmul>(st->pd);
    g_cache.emplace(key, st);
    ++g_misses;
    return st;
}

static int run_gemm(const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
                    const float* w_scale, bool w_scale_scalar, const float* bias,
                    const float* res_scale, void* out, int64_t M, int64_t K, int64_t N,
                    int dst_dt, sycl::queue* q, const char** impl_out) {
    try {
        if (M <= 0 || N <= 0 || K <= 0) return 0;
        auto st = get_state(M, K, N, dst_dt, bias != nullptr, w_scale_scalar,
                            res_scale != nullptr, 0, *q);
        if (impl_out) *impl_out = st->impl.c_str();
        dnnl::stream stream = dnnl::sycl_interop::make_stream(st->engine, *q);
        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC,
                     dnnl::memory(st->src_md, st->engine, const_cast<int8_t*>(a_i8)));
        args.emplace(DNNL_ARG_WEIGHTS,
                     dnnl::memory(st->wei_md, st->engine, const_cast<int8_t*>(w_i8)));
        args.emplace(DNNL_ARG_DST, dnnl::memory(st->dst_md, st->engine, out));
        args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
                     dnnl::memory(st->src_scale_md, st->engine, const_cast<float*>(a_scale)));
        args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
                     dnnl::memory(st->wei_scale_md, st->engine, const_cast<float*>(w_scale)));
        if (bias)
            args.emplace(DNNL_ARG_BIAS,
                         dnnl::memory(st->bias_md, st->engine, const_cast<float*>(bias)));
        if (res_scale)
            args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1,
                         dnnl::memory(st->res_scale_md, st->engine,
                                      const_cast<float*>(res_scale)));
        st->primitive->execute(stream, args);
        stream.wait();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[xpu_i8_gemm] ERROR: %s\n", e.what());
        return -1;
    }
}

extern "C" {

// Matches xuan launch_gemm_i8_bf16's core op: out = (a . w^T) * a_scale[m] * w_scale[n]
// + bias[n]; bf16 output. `w_scale_scalar` == 1 means w_scale points to a single f32.
// `res_scale` (optional, [N] f32) applies a oneDNN binary_mul post-op: out *= res_scale[n].
int xpu_i8_gemm_bf16(const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
                     const float* w_scale, int w_scale_scalar, const float* bias,
                     const float* res_scale, void* out_bf16, int64_t M, int64_t K, int64_t N,
                     sycl::queue* q, const char** impl_out) {
    return run_gemm(a_i8, w_i8, a_scale, w_scale, w_scale_scalar != 0, bias, res_scale,
                    out_bf16, M, K, N, 2, q, impl_out);
}

// Same with f32 output (for numerical comparison vs torch/CPU).
int xpu_i8_gemm_f32(const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
                    const float* w_scale, int w_scale_scalar, const float* bias,
                    float* out_f32, int64_t M, int64_t K, int64_t N, sycl::queue* q,
                    const char** impl_out) {
    return run_gemm(a_i8, w_i8, a_scale, w_scale, w_scale_scalar != 0, bias, nullptr,
                    out_f32, M, K, N, 0, q, impl_out);
}

// Same with f16 output.
int xpu_i8_gemm_f16(const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
                    const float* w_scale, int w_scale_scalar, const float* bias,
                    void* out_f16, int64_t M, int64_t K, int64_t N, sycl::queue* q,
                    const char** impl_out) {
    return run_gemm(a_i8, w_i8, a_scale, w_scale, w_scale_scalar != 0, bias, nullptr,
                    out_f16, M, K, N, 1, q, impl_out);
}

// Probe: returns the oneDNN impl_info_str for the requested problem (creates the
// primitive, which is then a cache hit for subsequent calls).
const char* xpu_i8_gemm_probe(int64_t M, int64_t K, int64_t N, int dst_dt, int has_bias,
                              int w_scale_scalar, int has_res_scale, sycl::queue* q) {
    try {
        auto st = get_state(M, K, N, dst_dt, has_bias != 0, w_scale_scalar != 0,
                            has_res_scale != 0, 0, *q);
        return st->impl.c_str();
    } catch (const std::exception& e) {
        static thread_local std::string s;
        s = std::string("ERROR: ") + e.what();
        return s.c_str();
    }
}

void xpu_i8_gemm_stats(int64_t* hits, int64_t* misses, int64_t* entries) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (hits) *hits = g_hits;
    if (misses) *misses = g_misses;
    if (entries) *entries = (int64_t)g_cache.size();
}

}  // extern "C"

}  // namespace xuan_xpu
