#include <sycl/sycl.hpp>
#include <cstdio>
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    auto d = q.get_device();
    std::printf("name=%s\n", d.get_info<sycl::info::device::name>().c_str());
    std::printf("max_compute_units=%u max_wg=%zu max_sg=%zu\n", d.get_info<sycl::info::device::max_compute_units>(), d.get_info<sycl::info::device::max_work_group_size>(), (size_t)d.get_info<sycl::info::device::max_num_sub_groups>());
    std::printf("local_mem_size=%llu\n", (unsigned long long)d.get_info<sycl::info::device::local_mem_size>());
    std::printf("max_work_item_sizes=%s\n", "n/a");
    return 0;
}
