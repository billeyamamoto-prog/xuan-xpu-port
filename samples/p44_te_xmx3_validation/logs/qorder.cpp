#include <sycl/sycl.hpp>
#include <cstdio>
int main(){ sycl::queue q; std::printf("default queue is_in_order=%d\n",(int)q.is_in_order());
 sycl::queue q2{sycl::default_selector_v, sycl::property::queue::in_order()}; std::printf("explicit queue is_in_order=%d\n",(int)q2.is_in_order()); return 0;}
