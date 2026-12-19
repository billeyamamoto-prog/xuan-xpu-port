#include "r9700/kernels.hpp"

namespace r9700::kernels {

namespace {

__device__ __forceinline__ int32_t find_mod_row(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
    if (n_segments <= 8) {
        for (int32_t i = 0; i < n_segments; ++i) {
            if (row >= segs[i].start && row < segs[i].stop) {
                return segs[i].mod_row;
            }
        }
        return -1;
    }
    int32_t lo = 0, hi = n_segments - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t st = segs[mid].start;
        int32_t sp = segs[mid].stop;
        if (row < st) {
            hi = mid - 1;
        } else if (row >= sp) {
            lo = mid + 1;
        } else {
            return segs[mid].mod_row;
        }
    }
    return -1;
}

struct alignas(16) BF16x8Pack {
    __hip_bfloat16 v[8];
};

template <int THREADS, int ROWS_PER_CTA>
__global__ __launch_bounds__(THREADS, 4)
void segmented_gated_residual_vec8_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ gate_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int32_t S,
    int32_t K,
    int32_t row_offset)
{
    const int32_t col = static_cast<int32_t>(blockIdx.x * THREADS + threadIdx.x) * 8;
    if (col >= K) return;

    const int32_t row_base = static_cast<int32_t>(blockIdx.y) * ROWS_PER_CTA;
    int32_t cached_mod_row = -2;
    float gv[8];

    #pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
        const int32_t row = row_base + r;
        if (row >= S) return;

        const int32_t mod_row = find_mod_row(segments_dev, n_segments, row + row_offset);
        if (mod_row < 0) continue;

        const int64_t row_off = static_cast<int64_t>(row) * K + col;
        const int64_t gate_off = static_cast<int64_t>(mod_row) * K + col;
        if (col + 8 <= K && ((row_off & 7) == 0) && ((gate_off & 7) == 0)) {
            if (mod_row != cached_mod_row) {
                BF16x8Pack pg = *reinterpret_cast<const BF16x8Pack*>(gate_table + gate_off);
                #pragma unroll
                for (int i = 0; i < 8; ++i) gv[i] = __bfloat162float(pg.v[i]);
                cached_mod_row = mod_row;
            }
            BF16x8Pack px = *reinterpret_cast<const BF16x8Pack*>(x + row_off);
            BF16x8Pack pd = *reinterpret_cast<const BF16x8Pack*>(delta + row_off);
            BF16x8Pack po;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float xv = __bfloat162float(px.v[i]);
                float dv = __bfloat162float(pd.v[i]);
                po.v[i] = __float2bfloat16(xv + dv * gv[i]);
            }
            *reinterpret_cast<BF16x8Pack*>(x + row_off) = po;
        } else {
            const int32_t c_end = (col + 8 < K) ? (col + 8) : K;
            for (int32_t c = col; c < c_end; ++c) {
                int64_t ro = static_cast<int64_t>(row) * K + c;
                int64_t go = static_cast<int64_t>(mod_row) * K + c;
                float xv = __bfloat162float(x[ro]);
                float dv = __bfloat162float(delta[ro]);
                float g = __bfloat162float(gate_table[go]);
                x[ro] = __float2bfloat16(xv + dv * g);
            }
        }
    }
}

} // namespace

void launch_segmented_gated_residual_inplace(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int32_t S, int32_t K, hipStream_t stream,
    int32_t row_offset)
{
    if (S <= 0 || K <= 0 || n_segments <= 0) return;
    const int32_t vec_cols = (K + 7) / 8;
    const uint32_t blocks_y = static_cast<uint32_t>((S + 3) / 4);
    if ((K & 7) == 0 && (vec_cols % 224 == 0)) {
        const uint32_t blocks_x = static_cast<uint32_t>(vec_cols / 224);
        hipLaunchKernelGGL(
            (segmented_gated_residual_vec8_kernel<224, 4>),
            dim3(blocks_x, blocks_y, 1), dim3(224), 0, stream,
            x, delta, gate_table, segments_dev, n_segments, S, K, row_offset);
    } else {
        const uint32_t blocks_x = static_cast<uint32_t>((vec_cols + 255) / 256);
        hipLaunchKernelGGL(
            (segmented_gated_residual_vec8_kernel<256, 4>),
            dim3(blocks_x, blocks_y, 1), dim3(256), 0, stream,
            x, delta, gate_table, segments_dev, n_segments, S, K, row_offset);
    }
}

} // namespace r9700::kernels
