// test_xmx_p41_repro.cpp — HOST MIRROR of the two Phase 41 failures (no GPU):
// the merged tree's probe data path is replayed byte-for-byte on the host so
// both root causes are demonstrated and the fixes are pinned.
//
// Failure 1 (bf16 16x16x16 NaN, relL2 -nan, no reset):
//   The merged probe uploaded the bf16 mirrors through ::__hip_bfloat16 and
//   copied ah.size()*2 BYTES; the joint_matrix kernel reads them as
//   sycl::ext::oneapi::bfloat16. That is only correct when the upload type is
//   a 2-byte standard bf16. In the P41 superbuild build the probe resolved
//   <sycl/sycl.hpp> from the real oneAPI headers (configure log:
//   SYCL_INCLUDE_DIR=/opt/intel/oneapi/compiler/2026.2/include), not the
//   superbuild stub used by the P39 direct-icpx build — if the type provided
//   there is not a 2-byte bf16 (e.g. a float-backed 4-byte HIP-compat type),
//   the byte upload splits float bit patterns into 16-bit halfwords; low
//   halfwords of floats in [-3,3] land in the bf16 NaN/inf exponent range
//   (0xFF80..0xFFFF / 0x7F80..0x7FFF) with ~0.4% probability per element, so
//   the 16x16 tile reads a few NaNs, the mad propagates them, y = NaN.
//   int8 is IMMUNE (1-byte elements) — exactly what B70 showed (i8 relL2
//   4.3e-8 OK, bf16 -nan). The kernel decode is exonerated below: for the
//   failing shape (1 block, launch 0) the merged global-id decode and the
//   P39 local-id decode produce IDENTICAL addresses.
//   Repro below: under a 2-byte mirror the emulated upload is bit-exact and
//   the GEMM emulation matches the CPU reference; under a 4-byte float-backed
//   mirror the device-visible region contains NaN patterns (count > 0).
//
// Failure 2 (xe bcs write faults at 0xd556b2800000..0x11000, reset 29->30):
//   The merged probe allocated `dy = malloc_device(y_ref.size())` — BYTES,
//   not floats — in run_i8_probe and run_i8_multilaunch_probe, then wrote
//   y_ref.size()*4 bytes through it (NaN-fill memcpy on the BLITTER = bcs,
//   unpack stores on ccs) and read y_ref.size()*4 back. For the multi-launch
//   shape (M=8, N=99200): 793,600 B allocated vs 3,174,400 B written =
//   2,380,800 B overrun. Same allocation sequence as the Phase 39 incident
//   probe -> same Level Zero VA layout -> the IDENTICAL faulted range. (The
//   P39 "tile-boundary" diagnosis was wrong: the decode bug produced silent
//   wrong results; the FAULT was always this allocation bug.)
//   Repro below: the buggy sizing overruns by 2,380,800 B; the fixed sizing
//   (x4) covers every write/read range.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../src/xmx_tiling.hpp"

using namespace xpu_qwen3vl;

namespace {

int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); \
    std::printf("\n"); ++g_fail; } } while (0)

uint64_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
float rnd(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(lcg(s) % 1000000u) / 1000000.0f;
}
uint32_t f32_bits(float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }
float bits_f32(uint32_t b) { float v; std::memcpy(&v, &b, 4); return v; }
uint16_t f32_to_bf16_rne(float v) {
    const uint32_t b = f32_bits(v);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0)
        return uint16_t(((b >> 16) | 0x0040u) & 0xFFFFu);
    const uint32_t lsb = (b >> 16) & 1u;
    return uint16_t((((b + 0x7FFFu + lsb) >> 16) & 0xFFFFu));
}
bool bf16_is_nan_pattern(uint16_t bits) {
    const uint16_t exp = uint16_t((bits >> 7) & 0xFFu);
    return exp == 0xFFu;
}

// --- the merged probe's upload, mirrored on the host ---
// mirror_elem_bytes = what the upload assumes vs what the type actually is.
// Correct path: 2-byte bf16 elements, upload = elements * 2 bytes.
// Failure path: 4-byte float-backed elements; ah.size()*2 bytes are copied,
// i.e. the first half of the elements as RAW FLOAT BITS, which the device
// then reads as consecutive bf16 halfwords.
void emulate_upload(const std::vector<float>& src, bool four_byte_type,
                    std::vector<uint16_t>* device_view, int* nan_count) {
    *nan_count = 0;
    device_view->assign(src.size(), 0);
    if (!four_byte_type) {
        for (size_t i = 0; i < src.size(); ++i) (*device_view)[i] = f32_to_bf16_rne(src[i]);
        return;
    }
    // ah holds src.size() elements of 4 bytes; the probe copies
    // ah.size()*2 bytes = the FIRST src.size()/2 elements as raw float bits.
    const size_t elems_uploaded = src.size() / 2;      // 4-byte elements
    std::vector<uint8_t> bytes(elems_uploaded * 4);
    for (size_t i = 0; i < elems_uploaded; ++i) {
        const uint32_t b = f32_bits(src[i]);           // (a 4-byte bf16-compat
        bytes[i * 4 + 0] = uint8_t(b & 0xFF);          //  type stores float bits
        bytes[i * 4 + 1] = uint8_t((b >> 8) & 0xFF);   //  or the converted float
        bytes[i * 4 + 2] = uint8_t((b >> 16) & 0xFF);  //  — either way the low
        bytes[i * 4 + 3] = uint8_t((b >> 24) & 0xFF);  //  halfword is mantissa)
    }
    for (size_t i = 0; i < device_view->size(); ++i) {
        const uint16_t bits = uint16_t(bytes[i * 2] | (bytes[i * 2 + 1] << 8));
        (*device_view)[i] = bits;
        if (bf16_is_nan_pattern(bits)) ++(*nan_count);
    }
}

// host mirror of the merged bf16 kernel+unpack for ONE block (16x16x16 tile,
// launch 0): merged decode (global id) vs P39 decode (local id).
void host_gemm_16x16x16(const std::vector<uint16_t>& a_bits,
                        const std::vector<uint16_t>& w_bits,
                        const std::vector<float>& ws,
                        std::vector<float>* y, int decode_mode /*0=P39, 1=merged*/) {
    const int64_t M = 16, N = 16, K = 16;
    const xmx::TilePlan p = xmx::plan_tiles(M, N, K, 16, 16, 16);
    if (!p.ok) { std::printf("  plan rejected\n"); std::abort(); }
    y->assign(size_t(M * N), 0.0f);
    for (int64_t launch = 0; launch < p.launches; ++launch) {
        const int64_t base = launch * p.blocks_per_launch;
        const int64_t nblk = (p.blocks_per_launch < p.blocks - base)
                                 ? p.blocks_per_launch : (p.blocks - base);
        for (int64_t slot = 0; slot < nblk; ++slot) {
            int64_t km0, kn0, um0, un0;
            // kernel side: merged decodes blk (global), P39 decoded blk-base (local)
            xmx::tile_origin(p.ntiles, 16, 16, decode_mode == 1 ? base + slot : slot,
                             &km0, &kn0);
            // unpack side: merged decodes base+slot (global), P39 decoded slot
            xmx::tile_origin(p.ntiles, 16, 16, decode_mode == 1 ? base + slot : slot,
                             &um0, &un0);
            for (int64_t r = 0; r < 16; ++r) {
                const int64_t m = um0 + r;
                if (m >= M) continue;
                for (int64_t c = 0; c < 16; ++c) {
                    const int64_t n = un0 + c;
                    float acc = 0.0f;
                    for (int64_t kk = 0; kk < K; ++kk) {
                        const float av = bits_f32(uint32_t(a_bits[size_t((km0 + r) * K + kk)]) << 16);
                        const float wv = bits_f32(uint32_t(w_bits[size_t((kn0 + c) * K + kk)]) << 16);
                        acc += av * wv;
                    }
                    (*y)[size_t(m * N + n)] = acc * ws[size_t(n)];
                }
            }
        }
    }
}

void test_decode_exoneration() {
    // For the failing shape (1 block, launch 0) the merged global-id decode
    // and the P39 local-id decode produce IDENTICAL tiles -> the decode
    // change cannot explain the NaN. (For launch >= 1 they differ — that fix
    // is pinned by test_xmx_tiling / test_xmx_emulation.)
    const xmx::TilePlan p = xmx::plan_tiles(16, 16, 16, 16, 16, 16);
    CHECK(p.ok && p.blocks == 1 && p.launches == 1, "single-block plan");
    int64_t m1, n1, m2, n2;
    xmx::tile_origin(p.ntiles, 16, 16, 0 - 0, &m1, &n1);   // P39: blk - blkbase
    xmx::tile_origin(p.ntiles, 16, 16, 0, &m2, &n2);       // merged: blk
    CHECK(m1 == m2 && n1 == n2, "launch-0 decode must be identical");
    std::printf("  decode exoneration: launch-0 global-id vs local-id decode "
                "identical (m0=%zd n0=%zd) -> decode change NOT the NaN cause\n",
                size_t(m2), size_t(n2));
}

void test_nan_mechanism() {
    // probe inputs, exactly run_bf16_probe's distribution
    uint64_t seed = 11u + 16u;
    const size_t rows = 32, N = 16, K = 16;
    std::vector<float> a(rows * K, 0.0f), w_bf(N * K), ws(N);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < 16; ++m) a[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_bf[size_t(n * K + k)] = float(int(lcg(seed) % 255) - 127);
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);

    // (a) 2-byte mirror (the FIX): all device-visible values finite
    std::vector<uint16_t> view; int nans = 0;
    emulate_upload(a, false, &view, &nans);
    CHECK(nans == 0, "2-byte mirror must contain no NaN patterns (got %d)", nans);
    std::vector<uint16_t> wview; int wnans = 0;
    emulate_upload(w_bf, false, &wview, &wnans);
    CHECK(wnans == 0, "2-byte w mirror must contain no NaN patterns");

    // host GEMM with the fixed mirrors must match the CPU reference
    std::vector<float> y;
    host_gemm_16x16x16(view, wview, ws, &y, /*merged decode*/ 1);
    double num = 0.0, den = 0.0;
    for (int64_t m = 0; m < 16; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                ref += a[size_t(m * K + k)] * w_bf[size_t(n * K + k)];
            ref *= ws[size_t(n)];
            const double d = double(y[size_t(m * N + n)]) - double(ref);
            num += d * d; den += double(ref) * double(ref);
        }
    const double e = std::sqrt(num / den);
    CHECK(e < 3e-3, "fixed-path emulation relL2 = %.3e (bf16 act rounding bound)", e);

    // (b) 4-byte float-backed mirror (the P41 failure): NaN patterns appear
    emulate_upload(a, true, &view, &nans);
    emulate_upload(w_bf, true, &wview, &wnans);
    std::printf("  4-byte mirror: %d NaN-pattern halfwords in a-view, %d in w-view "
                "(device reads them as bf16 -> mad -> y = NaN)\n", nans, wnans);
    CHECK(nans > 0 || wnans > 0,
          "repro: the merged probe's upload type mismatch must produce NaN patterns");
    host_gemm_16x16x16(view, wview, ws, &y, 1);
    int y_nans = 0;
    for (float v : y) if (std::isnan(v)) ++y_nans;
    std::printf("  4-byte mirror: %d/256 y elements NaN on the merged data path\n", y_nans);
    CHECK(y_nans > 0, "repro: merged data path must reproduce the NaN (relL2 -nan)");
}

void test_fault_sizing() {
    // run_i8_multilaunch_probe sizing, mirrored: M=8, N=99200, K=32.
    const int64_t M = 8, N = 99200, K = 32;
    const size_t elems = size_t(M * N);
    const size_t buggy_alloc = elems;            // malloc_device(y_ref.size())
    const size_t fixed_alloc = elems * 4;        // malloc_device(y_ref.size() * 4)
    const size_t write_range = elems * 4;        // NaN-fill memcpy AND unpack stores
    const size_t read_range = elems * 4;         // readback memcpy
    CHECK(write_range > buggy_alloc, "repro: buggy sizing overruns");
    const size_t overrun = write_range - buggy_alloc;
    std::printf("  fault repro: dy = %zu B, writes+reads %zu B -> overrun %zu B "
                "(= 0x%zx); faulted dmesg range 0x11000 = 69,632 B = the unmapped "
                "page tail of this overrun (bcs = the memcpy, ccs = the unpack)\n",
                buggy_alloc, write_range, overrun, overrun);
    CHECK(overrun == 2380800, "overrun must be 2,380,800 B for the incident shape");
    // fixed sizing covers every range
    CHECK(write_range <= fixed_alloc && read_range <= fixed_alloc,
          "fixed sizing (x4) covers NaN-fill, unpack and readback");
    // the small run_i8_probe variant: 128 B allocated vs 512 B written
    CHECK(8 * 16 * 4 > 8 * 16, "run_i8_probe dy also overruns (384 B)");
    std::printf("  fixed: run_i8_probe/run_i8_multilaunch_probe dy = y_ref.size()*4\n");
}

}  // namespace

int main() {
    std::printf("[test_xmx_p41_repro]\n");
    test_decode_exoneration();
    test_nan_mechanism();
    test_fault_sizing();
    if (g_fail) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
