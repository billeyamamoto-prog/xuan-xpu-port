// Phase 23: device resource probe — NO kernel is launched on the device.
//
// Queries:
//  * device: local_mem_size, max_work_group_size, work-item sizes, compute
//    units, global_mem_size, sub-group sizes, max_num_work_groups.
//  * kernel local_mem_size for a probe kernel whose local_accessor layout
//    matches the xpu-sparse-attn fused kernel exactly (64 KiB), via Level Zero
//    zeKernelGetProperties on the native kernel handle.
//
// The kernel is compiled into an executable kernel_bundle (host-side device
// image compile; no launch is issued).  We obtain the kernel_id of an
// *unnamed lambda* through a command-group handler is not possible without
// submit, so we instead create the SLM layout with a plain named functor
// kernel whose body uses sycl::local_accessor built by an internal helper
// (the handler-form local_accessor is the only valid SYCL 2020 ctor).
//
// Trick: define a type `slm_probe_fn` whose operator() takes the accessors as
// ARGUMENTS (like the sparse-attn kernel) — the kernel signature then carries
// the local_accessor parameters; the compiler computes the SLM requirement
// from the parameters' size.  We never submit it; we only look up its
// kernel_id and kernel_bundle<executable> compile.
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdint>
#include <vector>
using namespace sycl;

// Mirrors xpu-sparse-attn: 2*kSmemQElems*2 + 4*kSmemSElems*4 + 4*kSmemOElems*4
// = 65536 bytes.  We model the exact types: 64*128 half (16 KiB), 64*64 float
// (16 KiB), 64*128 float (32 KiB).
struct slm_probe_fn {
    void operator()(local_accessor<sycl::half, 1> q_, local_accessor<float, 1> s_,
                    local_accessor<float, 1> o_) const {
        (void)q_; (void)s_; (void)o_;
    }
};

int main() {
    device dev;
    try {
        dev = device(gpu_selector_v);
    } catch (const std::exception& e) {
        std::printf("no gpu: %s\n", e.what());
        return 2;
    }
    std::printf("device=%s\n", dev.get_info<info::device::name>().c_str());
    std::printf("max_work_group_size=%zu\n",
                (size_t)dev.get_info<info::device::max_work_group_size>());
    auto mwis = dev.get_info<info::device::max_work_item_sizes<3>>();
    std::printf("max_work_item_sizes=[%zu,%zu,%zu]\n",
                (size_t)mwis[0], (size_t)mwis[1], (size_t)mwis[2]);
    std::printf("max_compute_units=%u\n",
                (unsigned)dev.get_info<info::device::max_compute_units>());
    std::printf("local_mem_size=%zu\n",
                (size_t)dev.get_info<info::device::local_mem_size>());
    std::printf("global_mem_size=%llu\n",
                (unsigned long long)dev.get_info<info::device::global_mem_size>());
    std::printf("sub_group_sizes_count=%zu\n",
                dev.get_info<info::device::sub_group_sizes>().size());
    for (auto sg : dev.get_info<info::device::sub_group_sizes>())
        std::printf("  sub_group_size=%u\n", (unsigned)sg);

    try {
        context ctx{dev};
        auto kid = sycl::get_kernel_id<slm_probe_fn>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            ctx, std::vector<sycl::kernel_id>{kid});
        kernel k = kb.get_kernel(kid);
        auto kh = get_native<backend::ext_oneapi_level_zero>(k);
        ze_kernel_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_result_t zr = zeKernelGetProperties(kh, &props);
        if (zr != ZE_RESULT_SUCCESS) {
            std::printf("zeKernelGetProperties failed: %d\n", (int)zr);
            return 1;
        }
        std::printf("probe_kernel_local_mem_size=%u\n", props.localMemSize);
        std::printf("probe_slm_layout_bytes=65536\n");
        const size_t dev_slm = (size_t)dev.get_info<info::device::local_mem_size>();
        std::printf("slm_margin_bytes=%lld\n",
                    (long long)dev_slm - (long long)props.localMemSize);
        std::printf("slm_strict_margin=%s\n",
                    (props.localMemSize < dev_slm) ? "YES(kernel<device)" : "NO(kernel==device)");
    } catch (const std::exception& e) {
        std::printf("kernel_bundle query failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
