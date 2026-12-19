#include "r9700/bf16_gemm.hpp"
#include <hip/hip_fp16.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-copy-with-user-provided-copy"
#include <hipblaslt/hipblaslt.h>
#pragma clang diagnostic pop

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <vector>

namespace r9700::kernels {

namespace {

__device__ __forceinline__ float load_as_f32(const void* ptr, DType dt, int64_t idx) {
    if (dt == DType::F32) {
        return static_cast<const float*>(ptr)[idx];
    }
    if (dt == DType::F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(static_cast<const __hip_bfloat16*>(ptr)[idx]);
}

__global__ __launch_bounds__(256)
void fallback_gemm_f32acc_kernel(
    const void* __restrict__ a,
    DType a_dt,
    const void* __restrict__ b,
    DType b_dt,
    bool b_transposed,
    void* __restrict__ c,
    DType c_dt,
    const void* __restrict__ bias,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta)
{
    const int64_t total = static_cast<int64_t>(M) * N;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += stride) {
        const int32_t m = static_cast<int32_t>(idx / N);
        const int32_t n = static_cast<int32_t>(idx - static_cast<int64_t>(m) * N);
        float acc = 0.0f;
        if (b_transposed) {
            for (int32_t k = 0; k < K; ++k) {
                acc += load_as_f32(a, a_dt, static_cast<int64_t>(m) * K + k) *
                       load_as_f32(b, b_dt, static_cast<int64_t>(n) * K + k);
            }
        } else {
            for (int32_t k = 0; k < K; ++k) {
                acc += load_as_f32(a, a_dt, static_cast<int64_t>(m) * K + k) *
                       load_as_f32(b, b_dt, static_cast<int64_t>(k) * N + n);
            }
        }
        float out_v = alpha * acc;
        if (beta != 0.0f) {
            out_v += beta * load_as_f32(c, c_dt, idx);
        }
        if (bias != nullptr) {
            out_v += load_as_f32(bias, c_dt, n);
        }
        if (c_dt == DType::F32) {
            static_cast<float*>(c)[idx] = out_v;
        } else if (c_dt == DType::F16) {
            static_cast<__half*>(c)[idx] = __float2half(out_v);
        } else {
            static_cast<__hip_bfloat16*>(c)[idx] = __float2bfloat16(out_v);
        }
    }
}

bool map_hip_dtype(DType dt, hipDataType& out) {
    if (dt == DType::F32) {
        out = HIP_R_32F;
        return true;
    }
    if (dt == DType::BF16) {
        out = HIP_R_16BF;
        return true;
    }
    if (dt == DType::F16) {
        out = HIP_R_16F;
        return true;
    }
    return false;
}

struct CachedAlgoEntry {
    int32_t M;
    int32_t N;
    int32_t K;
    DType a_dt;
    DType c_dt;
    bool b_trans;
    bool has_bias;
    bool has_algo;
    hipblasLtMatmulAlgo_t algo;
};

struct BlasLtCache {
    std::mutex mu;
    std::vector<CachedAlgoEntry> entries;
};

} // namespace

BlasLtContext::~BlasLtContext() {
    release();
}

bool BlasLtContext::init(size_t workspace_bytes, void* external_workspace, std::string* err) {
    release();
    hipblasLtHandle_t h = nullptr;
    hipblasStatus_t st = hipblasLtCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS || !h) {
        if (err) *err = "hipblasLtCreate failed with status " + std::to_string(static_cast<int>(st));
        return false;
    }
    handle_ = reinterpret_cast<void*>(h);
    workspace_bytes_ = workspace_bytes;
    if (external_workspace != nullptr) {
        workspace_ = external_workspace;
        owns_workspace_ = false;
    } else if (workspace_bytes > 0) {
        hipError_t herr = hipMalloc(&workspace_, workspace_bytes);
        if (herr != hipSuccess) {
            hipblasLtDestroy(h);
            handle_ = nullptr;
            workspace_ = nullptr;
            workspace_bytes_ = 0;
            if (err) *err = std::string("hipMalloc workspace failed: ") + hipGetErrorString(herr);
            return false;
        }
        owns_workspace_ = true;
    }
    cache_ = new BlasLtCache();
    return true;
}

void BlasLtContext::release() {
    if (cache_) {
        delete static_cast<BlasLtCache*>(cache_);
        cache_ = nullptr;
    }
    if (owns_workspace_ && workspace_) {
        (void)hipFree(workspace_);
    }
    workspace_ = nullptr;
    workspace_bytes_ = 0;
    owns_workspace_ = false;
    if (handle_) {
        hipblasLtDestroy(reinterpret_cast<hipblasLtHandle_t>(handle_));
        handle_ = nullptr;
    }
}

bool BlasLtContext::gemm(
    const void* a,
    DType a_dtype,
    const void* b,
    DType b_dtype,
    bool b_transposed,
    void* c,
    DType c_dtype,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta,
    const void* bias,
    hipStream_t stream,
    std::string* err) const
{
    if (!handle_) {
        if (err) *err = "BlasLtContext is not initialized";
        return false;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return true;
    }
    if (a_dtype != b_dtype) {
        if (err) *err = "BlasLtContext::gemm requires matching A and B dtypes";
        return false;
    }
    hipDataType ha{}, hb{}, hc{};
    if (!map_hip_dtype(a_dtype, ha) || !map_hip_dtype(b_dtype, hb) || !map_hip_dtype(c_dtype, hc)) {
        if (err) *err = "Unsupported DType in BlasLtContext::gemm";
        return false;
    }
    if (a_dtype == DType::F32 && c_dtype != DType::F32) {
        if (err) *err = "F32 inputs require F32 output in BlasLtContext::gemm";
        return false;
    }

    auto h = reinterpret_cast<hipblasLtHandle_t>(handle_);
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t lay_first = nullptr;
    hipblasLtMatrixLayout_t lay_second = nullptr;
    hipblasLtMatrixLayout_t lay_c = nullptr;

    hipblasStatus_t st = hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        if (err) *err = "hipblasLtMatmulDescCreate failed";
        return false;
    }

    hipblasOperation_t op_first = b_transposed ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t op_second = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_first, sizeof(op_first));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_second, sizeof(op_second));

    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
        int32_t bias_dt = static_cast<int32_t>(hc);
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }

    const hipblasStatus_t st_l1 = b_transposed
        ? hipblasLtMatrixLayoutCreate(&lay_first, hb, K, N, K)
        : hipblasLtMatrixLayoutCreate(&lay_first, hb, N, K, N);
    const hipblasStatus_t st_l2 = hipblasLtMatrixLayoutCreate(&lay_second, ha, K, M, K);
    const hipblasStatus_t st_lc = hipblasLtMatrixLayoutCreate(&lay_c, hc, N, M, N);
    if (st_l1 != HIPBLAS_STATUS_SUCCESS ||
        st_l2 != HIPBLAS_STATUS_SUCCESS ||
        st_lc != HIPBLAS_STATUS_SUCCESS ||
        !lay_first || !lay_second || !lay_c) {
        if (lay_c) hipblasLtMatrixLayoutDestroy(lay_c);
        if (lay_second) hipblasLtMatrixLayoutDestroy(lay_second);
        if (lay_first) hipblasLtMatrixLayoutDestroy(lay_first);
        hipblasLtMatmulDescDestroy(desc);
        if (err) *err = "hipblasLtMatrixLayoutCreate failed";
        return false;
    }

    auto* cache_ptr = static_cast<BlasLtCache*>(cache_);
    CachedAlgoEntry hit_val{};
    bool has_hit = false;
    if (cache_ptr) {
        std::lock_guard<std::mutex> lk(cache_ptr->mu);
        for (const auto& e : cache_ptr->entries) {
            if (e.M == M && e.N == N && e.K == K &&
                e.a_dt == a_dtype && e.c_dt == c_dtype &&
                e.b_trans == b_transposed && e.has_bias == has_bias) {
                hit_val = e;
                has_hit = true;
                break;
            }
        }
    }

    bool ok = false;
    if (has_hit && hit_val.has_algo) {
        st = hipblasLtMatmul(
            h, desc, &alpha,
            b, lay_first,
            a, lay_second,
            &beta,
            c, lay_c,
            c, lay_c,
            &hit_val.algo,
            workspace_,
            workspace_bytes_,
            stream);
        ok = (st == HIPBLAS_STATUS_SUCCESS);
    }

    if (!ok && (!has_hit || hit_val.has_algo)) {
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS && pref != nullptr) {
            hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_));

            hipblasLtMatmulHeuristicResult_t heur[4];
            int returned = 0;
            st = hipblasLtMatmulAlgoGetHeuristic(
                h, desc, lay_first, lay_second, lay_c, lay_c, pref, 4, heur, &returned);

            CachedAlgoEntry new_entry{M, N, K, a_dtype, c_dtype, b_transposed, has_bias, false, {}};
            if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                for (int i = 0; i < returned; ++i) {
                    st = hipblasLtMatmul(
                        h, desc, &alpha,
                        b, lay_first,
                        a, lay_second,
                        &beta,
                        c, lay_c,
                        c, lay_c,
                        &heur[i].algo,
                        workspace_,
                        workspace_bytes_,
                        stream);
                    if (st == HIPBLAS_STATUS_SUCCESS) {
                        ok = true;
                        new_entry.has_algo = true;
                        new_entry.algo = heur[i].algo;
                        break;
                    }
                }
            }
            hipblasLtMatmulPreferenceDestroy(pref);

            if (cache_ptr && !has_hit && (new_entry.has_algo || returned == 0)) {
                std::lock_guard<std::mutex> lk(cache_ptr->mu);
                bool exists = false;
                for (const auto& e : cache_ptr->entries) {
                    if (e.M == M && e.N == N && e.K == K &&
                        e.a_dt == a_dtype && e.c_dt == c_dtype &&
                        e.b_trans == b_transposed && e.has_bias == has_bias) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    cache_ptr->entries.push_back(new_entry);
                }
            }
        }
    }

    hipblasLtMatrixLayoutDestroy(lay_c);
    hipblasLtMatrixLayoutDestroy(lay_second);
    hipblasLtMatrixLayoutDestroy(lay_first);
    hipblasLtMatmulDescDestroy(desc);

    if (!ok) {
        std::fprintf(stderr,
                     "[r9700::kernels::BlasLtContext] WARNING: hipBLASLt fallback to scalar GEMM kernel "
                     "(M=%d N=%d K=%d a_dt=%d c_dt=%d bias=%d b_trans=%d)\n",
                     M, N, K, static_cast<int>(a_dtype), static_cast<int>(c_dtype),
                     has_bias ? 1 : 0, b_transposed ? 1 : 0);
        if (std::getenv("R9700_UPSCALER_PROFILE")) {
            std::printf("  [BlasLt FALLBACK] M=%d N=%d K=%d bias=%d b_trans=%d\n",
                        M, N, K, has_bias ? 1 : 0, b_transposed ? 1 : 0);
        }
        const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        const uint64_t needed_blocks = (total + 255ULL) / 256ULL;
        constexpr uint64_t kMaxGridX = 2147483647ULL;
        const uint32_t blocks = static_cast<uint32_t>(
            needed_blocks > kMaxGridX ? kMaxGridX : needed_blocks);
        fallback_gemm_f32acc_kernel<<<blocks, 256, 0, stream>>>(
            a, a_dtype, b, b_dtype, b_transposed, c, c_dtype, bias, M, N, K, alpha, beta);
    }

    return true;
}

} // namespace r9700::kernels
