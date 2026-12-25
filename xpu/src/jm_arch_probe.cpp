#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#include <cstdio>
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    auto arch = q.get_device().get_info<sycl::ext::oneapi::experimental::info::device::architecture>();
    std::printf("arch id=%llu\n", (unsigned long long)arch);
    return 0;
}
