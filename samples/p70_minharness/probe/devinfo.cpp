// Phase 69: pure device-info query. NO kernel launch, NO queue, no memory.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstddef>
int main() {
    for (auto& d : sycl::device::get_devices()) {
        std::printf("device: %s | vendor=%s | is_cpu=%d is_gpu=%d\n",
                    d.get_info<sycl::info::device::name>().c_str(),
                    d.get_info<sycl::info::device::vendor>().c_str(),
                    (int)d.is_cpu(), (int)d.is_gpu());
        try {
            size_t lms = d.get_info<sycl::info::device::local_mem_size>();
            size_t mwg = d.get_info<sycl::info::device::max_work_group_size>();
            auto mwis = d.get_info<sycl::info::device::max_work_item_sizes<3>>();
            std::printf("  local_memory_size=%zu max_work_group_size=%zu max_work_item_sizes=[%zu,%zu,%zu]\n",
                        lms, mwg, (size_t)mwis[0], (size_t)mwis[1], (size_t)mwis[2]);
            try {
                auto sub = d.get_info<sycl::info::device::sub_group_sizes>();
                std::printf("  sub_group_sizes:");
                for (auto s : sub) std::printf(" %zu", (size_t)s);
                std::printf("\n");
            } catch (...) { std::printf("  sub_group_sizes: query unsupported\n"); }
        } catch (const std::exception& e) {
            std::printf("  query error: %s\n", e.what());
        }
    }
    return 0;
}
