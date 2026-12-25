#include <sycl/sycl.hpp>
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
using dnnl::memory;
int main(){
  sycl::queue q{sycl::property::queue::in_order{}};
  dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);
  const int C=3,D=4,Ta=5;
  auto mdA = dnnl::memory::desc(dnnl::memory::dims{C,D}, dnnl::memory::data_type::bf16, dnnl::memory::dims{D,1});
  auto mdB = dnnl::memory::desc(dnnl::memory::dims{D,Ta}, dnnl::memory::data_type::bf16, dnnl::memory::dims{Ta,1});
  auto mdC = dnnl::memory::desc(dnnl::memory::dims{C,Ta}, dnnl::memory::data_type::bf16, dnnl::memory::dims{Ta,1});
  dnnl::primitive_attr attr; attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
  auto mdBias = dnnl::memory::desc(dnnl::memory::dims{1,Ta}, dnnl::memory::data_type::bf16, dnnl::memory::dims{Ta,1});
  auto pd = dnnl::matmul::primitive_desc(eng, mdA, mdB, mdBias, mdC, attr);
  auto sp = pd.scratchpad_desc();
  void* a = sycl::malloc_device(256, q); void* b = sycl::malloc_device(256, q); void* c = sycl::malloc_device(256, q);
  void* ws = sycl::malloc_device(std::max<size_t>(1, sp.get_size()), q);
  std::vector<unsigned short> hbias(Ta);
  std::vector<unsigned short> ha(C*D), hb(D*Ta), hc(C*Ta,0);
  uint32_t x=7; auto rnd=[&](){ x=x*1664525+1013904223; return float((x>>8)&0xffffff)/16777216.f*2-1; };
  auto bf=[](float v){ uint32_t u; memcpy(&u,&v,4); u+=0x7fff+((u>>16)&1); return (unsigned short)(u>>16); };
  auto fb=[](unsigned short s){ uint32_t u=s<<16; float f; memcpy(&f,&u,4); return f; };
  for(auto&v:ha) v=bf(rnd()); for(auto&v:hb) v=bf(rnd());
  for (auto& v : hbias) v = bf(rnd());
  void* bias = sycl::malloc_device(256, q);
  q.memcpy(bias, hbias.data(), hbias.size()*2).wait();
  q.memcpy(a, ha.data(), ha.size()*2).wait(); q.memcpy(b, hb.data(), hb.size()*2).wait();
  std::unordered_map<int, dnnl::memory> args;
  args.emplace(DNNL_ARG_SRC, memory(mdA, eng, a));
  args.emplace(DNNL_ARG_WEIGHTS, memory(mdB, eng, b));
  args.emplace(DNNL_ARG_DST, memory(mdC, eng, c));
  args.emplace(DNNL_ARG_BIAS, memory(mdBias, eng, bias));
  args.emplace(DNNL_ARG_SCRATCHPAD, memory(sp, eng, ws));
  dnnl::matmul(pd).execute(strm, args);
  q.memcpy(hc.data(), c, hc.size()*2).wait();
  double err=0, den=0;
  for(int m=0;m<C;m++) for(int n=0;n<Ta;n++){
    float acc=fb(hbias[n]); for(int k=0;k<D;k++) acc+=fb(ha[m*D+k])*fb(hb[k*Ta+n]);
    float g=fb(hc[m*Ta+n]); err+=(g-acc)*(g-acc); den+=acc*acc;
    printf("m%d n%d got=%.4f ref=%.4f\n", m,n,g,acc);
  }
  printf("relL2=%.3e\n", std::sqrt(err/den));
  return 0;
}
