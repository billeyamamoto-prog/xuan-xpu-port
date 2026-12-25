#include <sycl/sycl.hpp>
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <cstdio>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
int main(){
  sycl::queue q{sycl::property::queue::in_order{}};
  dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
  const int M=3,K=4,N=5;
  auto mdA = dnnl::memory::desc(dnnl::memory::dims{M,K}, dnnl::memory::data_type::bf16, dnnl::memory::dims{K,1});
  auto mdB = dnnl::memory::desc(dnnl::memory::dims{K,N}, dnnl::memory::data_type::bf16, dnnl::memory::dims{N,1});
  auto mdC = dnnl::memory::desc(dnnl::memory::dims{M,N}, dnnl::memory::data_type::bf16, dnnl::memory::dims{N,1});
  // try {M,1} strides {1,0} (bias per row)
  auto bf=[](float v){ uint32_t u; memcpy(&u,&v,4); u+=0x7fff+((u>>16)&1); return (unsigned short)(u>>16); };
  auto fb=[](unsigned short s){ uint32_t u=s<<16; float f; memcpy(&f,&u,4); return f; };
  std::vector<unsigned short> ha(M*K), hb(K*N), hbias(M);
  for (int i=0;i<M*K;i++) ha[i]=bf(0.1f*(i%5)-0.2f);
  for (int i=0;i<K*N;i++) hb[i]=bf(0.05f*(i%7)-0.1f);
  for (int i=0;i<M;i++) hbias[i]=bf(1.0f+i);
  void* a=sycl::malloc_device(256,q); void* b=sycl::malloc_device(256,q); void* c=sycl::malloc_device(256,q); void* bias=sycl::malloc_device(64,q);
  q.memcpy(a,ha.data(),ha.size()*2).wait(); q.memcpy(b,hb.data(),hb.size()*2).wait(); q.memcpy(bias,hbias.data(),hbias.size()*2).wait();
  for (int variant=0; variant<2; variant++) {
    try {
      dnnl::memory::desc mdBias;
      if (variant==0) mdBias = dnnl::memory::desc(dnnl::memory::dims{M,1}, dnnl::memory::data_type::bf16, dnnl::memory::dims{1,0});
      else mdBias = dnnl::memory::desc(dnnl::memory::dims{M,1}, dnnl::memory::data_type::bf16, dnnl::memory::dims{1,1});
      dnnl::primitive_attr attr; attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
      auto pd = dnnl::matmul::primitive_desc(eng, mdA, mdB, mdBias, mdC, attr);
      auto sp = pd.scratchpad_desc();
      void* ws=sycl::malloc_device(std::max<size_t>(1,sp.get_size()),q);
      std::unordered_map<int, dnnl::memory> args;
      args.emplace(DNNL_ARG_SRC, dnnl::memory(mdA, eng, a));
      args.emplace(DNNL_ARG_WEIGHTS, dnnl::memory(mdB, eng, b));
      args.emplace(DNNL_ARG_DST, dnnl::memory(mdC, eng, c));
      args.emplace(DNNL_ARG_BIAS, dnnl::memory(mdBias, eng, bias));
      args.emplace(DNNL_ARG_SCRATCHPAD, dnnl::memory(sp, eng, ws));
      auto strm = dnnl::sycl_interop::make_stream(eng, q);
      dnnl::matmul(pd).execute(strm, args);
      std::vector<unsigned short> hc(M*N);
      q.memcpy(hc.data(), c, hc.size()*2).wait();
      double num=0, den=0;
      for (int m=0;m<M;m++) for (int n=0;n<N;n++) {
        float acc=fb(hbias[m]); for (int k=0;k<K;k++) acc+=fb(ha[m*K+k])*fb(hb[k*N+n]);
        double e=fb(hc[m*N+n])-acc; num+=e*e; den+=acc*acc;
      }
      printf("variant %d accepted, relL2=%.3e\n", variant, sqrt(num/den));
    } catch (const std::exception& e) { printf("variant %d threw: %s\n", variant, e.what()); }
  }
  return 0;
}
