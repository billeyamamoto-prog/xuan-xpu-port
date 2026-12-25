// Query the device's advertised XMX (matrix_combinations) for bf16/int8.
#include <sycl/sycl.hpp>
#include <cstdio>
namespace sm = sycl::ext::oneapi::experimental::matrix;
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    auto d = q.get_device();
    std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
    try {
        auto combos = d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (auto& c : combos) {
            std::printf("combo atype=%d btype=%d ctype=%d dtype=%d m=%zu n=%zu k=%zu maxm=%zu maxn=%zu maxk=%zu\n",
                        (int)c.atype, (int)c.btype, (int)c.ctype, (int)c.dtype, c.msize, c.nsize, c.ksize,
                        c.max_msize, c.max_nsize, c.max_ksize);
        }
    } catch (std::exception& e) { std::printf("combinations query failed: %s\n", e.what()); }
    return 0;
}
