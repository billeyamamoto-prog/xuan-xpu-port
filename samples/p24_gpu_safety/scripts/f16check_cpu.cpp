// Phase 24: exercise the DEVICE f16_output_check (the same function the
// F16 fast path calls) on the CPU SYCL device -- not the GPU -- with
// crafted f16 buffers: finite, NaN, Inf, and a large-error case.
#include <sycl/sycl.hpp>
#include "vae_perf_opt.hpp"
#include "vae_perf_opt.cpp"  // for the anonymous-namespace f16_output_check
#include <cstdio>
#include <cstring>
#include <vector>
using namespace sycl;
using namespace xpu_vae_perf_opt;
static int g_fail = 0;

static void test_check(queue& q, const char* name, const std::vector<uint16_t>& bits,
                       const std::vector<float>* ref, bool expect) {
    uint16_t* d_out = malloc_device<uint16_t>(bits.size() ? bits.size() : 1, q);
    auto* pin = malloc_host<uint16_t>(bits.size() ? bits.size() : 1, q);
    std::memcpy(pin, bits.data(), bits.size() * 2);
    q.memcpy(d_out, pin, bits.size() * 2).wait();
    free(pin, q);
    float* d_ref = nullptr;
    if (ref) {
        d_ref = malloc_device<float>(ref->size(), q);
        auto* pinr = malloc_host<float>(ref->size(), q);
        std::memcpy(pinr, ref->data(), ref->size() * 4);
        q.memcpy(d_ref, pinr, ref->size() * 4).wait();
        free(pinr, q);
    }
    uint32_t* flag = malloc_device<uint32_t>(1, q);
    std::string err;
    bool ok = f16_output_check(q, d_out, (int64_t)bits.size(), d_ref, flag, &err, name);
    std::printf("%-28s ok=%d expect=%d %s | %s\n", name, (int)ok, (int)expect,
                ok == expect ? "PASS" : "FAIL", err.c_str());
    if (ok != expect) ++g_fail;
    free(d_out, q); if (d_ref) free(d_ref, q); free(flag, q);
}
int main() {
    try {
        queue q{cpu_selector_v, property::queue::in_order{}};
        std::printf("device=%s (CPU -- no GPU work)\n",
                    q.get_device().get_info<info::device::name>().c_str());
        const std::vector<float> ref = {1.0f, -1.0f, 2.0f, 0.0f};
        test_check(q, "finite_ok", {0x3C00, 0xBC00, 0x4000, 0x0000}, &ref, true);
        test_check(q, "nan_reject", {0x3C00, 0x7E00, 0x4000, 0x0000}, &ref, false);
        test_check(q, "inf_reject", {0x3C00, 0x7C00, 0x4000, 0x0000}, &ref, false);
        test_check(q, "ninf_reject", {0x3C00, 0xFC00, 0x4000, 0x0000}, &ref, false);
        test_check(q, "nan_noref_reject", {0x7E00}, nullptr, false);
        test_check(q, "inf_noref_reject", {0x7C00}, nullptr, false);
        test_check(q, "finite_noref_ok", {0x3C00, 0xBC00}, nullptr, true);
        // finite but huge relL2 (values 4.0, 0 vs ref 1.0, -1.0)
        test_check(q, "large_relL2_reject", {0x4400, 0x0000}, &ref, false);
        // small error: 1.00195, -1.0, 2.0, 0 vs ref
        test_check(q, "small_relL2_ok", {0x3C02, 0xBC00, 0x4000, 0x0000}, &ref, true);
        // empty buffer
        test_check(q, "empty_ok", {}, &ref, true);
        // phase-23 signature: non-finite output, no reference
        test_check(q, "phase23_signature_noref", {0x7C00, 0x7C00}, nullptr, false);
        std::printf("=== f16_output_check device-kernel (CPU) fail=%d ===\n", g_fail);
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
}
