#include <sycl/sycl.hpp>
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <cstdio>
int main(){
  sycl::queue q{sycl::property::queue::in_order{}};
  dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
  const int N=1,C=2,T=4,H=6,W=6,Cout=2,Kt=2,Kh=2,Kw=2;
  const int oT=T-Kt+1,oH=H-Kh+1,oW=W-Kw+1;
  for (auto dt : {dnnl::memory::data_type::bf16, dnnl::memory::data_type::f16}) {
    try {
      auto src = dnnl::memory::desc({N,C,T,H,W}, dt, dnnl::memory::format_tag::ncdhw);
      auto wei = dnnl::memory::desc({Cout,C,Kt,Kh,Kw}, dt, dnnl::memory::format_tag::oidhw);
      auto dst = dnnl::memory::desc({N,Cout,oT,oH,oW}, dt, dnnl::memory::format_tag::ncdhw);
      auto bias = dnnl::memory::desc({Cout}, dt, dnnl::memory::format_tag::a);
      dnnl::primitive_attr attr; attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
      auto pd = dnnl::convolution_forward::primitive_desc(eng, dnnl::prop_kind::forward_inference,
        dnnl::algorithm::convolution_direct, src, wei, bias, dst, {1,1,1}, {0,0,0}, {0,0,0}, attr);
      printf("dt=%d impl=%s scratchpad=%zu (scratchpad_desc size=%zu)\n", (int)dt, pd.impl_info_str(), (size_t)pd.scratchpad_desc().get_size(), (size_t)pd.scratchpad_desc().get_size());
    } catch (const std::exception& e) { printf("dt=%d threw: %s\n", (int)dt, e.what()); }
  }
  return 0;
}
