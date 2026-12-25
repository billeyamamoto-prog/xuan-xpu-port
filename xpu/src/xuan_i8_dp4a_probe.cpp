// Probe: SYCL sub-group (SIMD) int8 dp4a-style dot product without joint_matrix, to see raw SIMD
// throughput on B70 for reference. Compares lscal (int8 x int8 -> int32) brute force.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <chrono>
int main(){ sycl::queue q{sycl::gpu_selector_v}; auto d=q.get_device(); std::printf("%s\n", d.get_info<sycl::info::device::name>().c_str()); return 0; }
