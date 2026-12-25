// Phase 64 CPU-only preflight (NO SYCL queue, NO GPU): mirror of the
// row-tiling arithmetic in the p64 wrappers (PHASE64-F1, row_tile_for +
// per-launch caps + launch counts) for a table of chunk_rows R.  It compiles
// against dit_perf_opt.hpp only (constants/types), never creates a device
// object.  The functions below are a line-for-line C++ restatement of the
// wrapper arithmetic (the wrappers themselves are SYCL device-path code and
// are exercised on the GPU run; this table is the static reachability check).
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <string>

using namespace xpu_dit_perf_opt;
static constexpr int64_t kRowTileSlmCapBytes = static_cast<int64_t>(kMaxSlmBytes);  // == p64 wrapper

static constexpr int64_t kNoRowTile = 0;
static int64_t row_tile_for(int64_t R, int64_t wi_per_row, int64_t slm_per_row, int64_t cap_wi,
                            int64_t cap_slm) {
    if (wi_per_row <= 0 || slm_per_row < 0) return kNoRowTile;
    if (wi_per_row > cap_wi || slm_per_row > cap_slm) return kNoRowTile;
    int64_t rt = R;
    rt = std::min(rt, cap_wi / wi_per_row);
    if (slm_per_row > 0) rt = std::min(rt, cap_slm / slm_per_row);
    return rt;
}
struct Caps { int64_t rt, wi_max, slm, launches; const char* note; };

static Caps kv_caps(int32_t R, int32_t hidden, int32_t inner, int32_t H, int32_t group) {
    const int64_t cap = kMaxWorkItemsPerLaunch, slm_cap = kRowTileSlmCapBytes;
    const int64_t qkv = 3 * (int64_t)inner;
    const int64_t slm_pro = (256 + (int64_t)hidden + group) * 4;
    const int64_t gemm_out_chunk = cap / 64;  // 1536
    if (slm_pro > slm_cap || 256 > cap || H > cap) return {0, 0, 0, 0, "FAIL-CLOSED"};  // per-kernel
    int64_t a = row_tile_for(R, 256, slm_pro, cap, slm_cap);
    int64_t b = row_tile_for(R, H, 0, cap, slm_cap);
    if (a == kNoRowTile || b == kNoRowTile) return {0, 0, 0, 0, "FAIL-CLOSED"};
    int64_t rt = std::min(a, b);
    int64_t launches = 0, wi_max = 0, slm_max = 0;
    for (int32_t r0 = 0; r0 < R; r0 += (int32_t)rt) {
        int32_t rows = std::min<int32_t>((int32_t)rt, R - r0);
        launches += 1; wi_max = std::max<int64_t>(wi_max, (int64_t)rows * 256);
        slm_max = std::max<int64_t>(slm_max, (int64_t)rows * slm_pro);
        int64_t out = (int64_t)rows * qkv;
        int64_t nchunks = (out + gemm_out_chunk - 1) / gemm_out_chunk;
        launches += nchunks;
        wi_max = std::max<int64_t>(wi_max, std::min(out, gemm_out_chunk) * 64);
        int64_t rope_tile = std::max<int64_t>(1, cap / H);
        int64_t nrope = (rows + rope_tile - 1) / rope_tile;
        launches += nrope;
        wi_max = std::max<int64_t>(wi_max, std::min<int64_t>(rows, rope_tile) * H);
    }
    return {rt, wi_max, slm_max, launches, "ok"};
}

static Caps mlp_caps(int32_t R, int32_t hidden, int32_t ffn, int32_t group) {
    const int64_t cap = kMaxWorkItemsPerLaunch, slm_cap = kRowTileSlmCapBytes;
    const int64_t slm_mlp = (int64_t)ffn * 4 + ffn + (int64_t)group * 4;
    const int64_t slm_pro = (256 + (int64_t)hidden + group) * 4;
    if (slm_mlp > slm_cap || slm_pro > slm_cap || 256 > cap) return {0, 0, 0, 0, "FAIL-CLOSED"};  // per-kernel
    int64_t rt = row_tile_for(R, 256, slm_mlp, cap, slm_cap);
    rt = std::min(rt, row_tile_for(R, 256, slm_pro, cap, slm_cap));
    if (rt <= 0) return {0, 0, 0, 0, "FAIL-CLOSED"};
    int64_t launches = 0, wi_max = 0, slm_max = 0;
    for (int32_t r0 = 0; r0 < R; r0 += (int32_t)rt) {
        int32_t rows = std::min<int32_t>((int32_t)rt, R - r0);
        launches += 2;  // prologue + MLP tile
        wi_max = std::max<int64_t>(wi_max, (int64_t)rows * 256);
        slm_max = std::max<int64_t>(slm_max, std::max((int64_t)rows * slm_pro, (int64_t)rows * slm_mlp));
    }
    return {rt, wi_max, slm_max, launches, "ok"};
}

int main() {
    const int32_t hidden = kHidden, inner = kInner, H = kHeads, ffn = kFfn, g = kConvrotGroup;
    std::printf("limits: WI/launch <= %d, cumulative SLM/launch <= %zu B\n", kMaxWorkItemsPerLaunch, kMaxSlmBytes);
    std::printf("per-WG SLM: kv prologue %d B, kv GEMM 64x8 = 512 B, mlp prologue %d B, mlp tile %d B\n",
                (256 + hidden + g) * 4, (256 + hidden + g) * 4, ffn * 4 + ffn + g * 4);
    int32_t Rs[] = {1, 2, 3, 4, 5, 6, 16, 32, 64, 128, 256, 384, 1024, 8192, 98304};
    int fail = 0;
    for (int32_t R : Rs) {
        Caps k = kv_caps(R, hidden, inner, H, g);
        Caps m = mlp_caps(R, hidden, ffn, g);
        bool ok = (k.note[0] == 'o') && (m.note[0] == 'o') && k.rt > 0 && m.rt > 0 &&
                  k.wi_max <= kMaxWorkItemsPerLaunch && k.slm <= kMaxSlmBytes &&
                  m.wi_max <= kMaxWorkItemsPerLaunch && m.slm <= kMaxSlmBytes;
        if (!ok) ++fail;
        std::printf("R=%-5d | KV: rt=%lld wi_max=%lld slm=%lld launches=%lld [%s] | MLP: rt=%lld wi_max=%lld slm=%lld launches=%lld [%s] | %s\n",
                    R, (long long)k.rt, (long long)k.wi_max, (long long)k.slm, (long long)k.launches, k.note,
                    (long long)m.rt, (long long)m.wi_max, (long long)m.slm, (long long)m.launches, m.note,
                    ok ? "PASS" : "CHECK");
    }
    // fail-closed dims: ffn so large that the MLP per-WG SLM > 131,072 B (no row tile can help)
    {
        int32_t big_ffn = 30000;  // 30000*5 + 1024 = 151,024 B > 131,072
        Caps m = mlp_caps(1, hidden, big_ffn, g);
        bool fc = std::string(m.note).find("FAIL-CLOSED") != std::string::npos;
        std::printf("mlp ffn=%d (per-WG SLM %d B): %s -> %s\n", big_ffn, big_ffn * 5 + g * 4, m.note, fc ? "PASS (fail-closed)" : "CHECK");
        if (!fc) ++fail;
    }
    std::printf("CAP TABLE: failures=%d\n", fail);
    return fail ? 1 : 0;
}
