#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdint>
#include <vector>
using namespace sycl;
struct slm_probe_fn {
    void operator()(local_accessor<sycl::half, 1> q_, local_accessor<float, 1> s_,
                    local_accessor<float, 1> o_) const {
        (void)q_; (void)s_; (void)o_;
    }
};
int main() {
    device dev = device(gpu_selector_v);
    context ctx{dev};
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx);
    auto ids = kb.get_kernel_ids();
    std::printf("kernel_ids=%zu\n", ids.size());
    for (auto& id : ids) {
        try {
            kernel k = kb.get_kernel(id);
            auto name = k.get_info<info::kernel::function_name>();
            auto kh = get_native<backend::ext_oneapi_level_zero>(k);
            ze_kernel_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
            ze_result_t zr = zeKernelGetProperties(kh, &props);
            std::printf("  id=%s localMemSize=%u wgSize=%u/%u/%u\n", name.c_str(),
                        props.localMemSize, props.requiredGroupSizeX,
                        props.requiredGroupSizeY, props.requiredGroupSizeZ);
        } catch (const std::exception& e) {
            std::printf("  (id failed: %s)\n", e.what());
        }
    }
    return 0;
}
