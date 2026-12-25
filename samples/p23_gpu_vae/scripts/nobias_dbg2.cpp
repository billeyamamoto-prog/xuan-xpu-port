#include <sycl/sycl.hpp>
#include "vae_perf_opt.hpp"
#include <cstdio>
#include <vector>
#include <cstring>
using namespace sycl;
using namespace xpu_vae_perf_opt;
static uint16_t bf(float v){return f32_to_bf16_rne(v);}
template<typename T> static void h2d(queue&q, T* d, const std::vector<T>& s){
  T* p=(T*)malloc_host<T>(s.size(),q); std::memcpy(p,s.data(),s.size()*sizeof(T));
  q.memcpy(d,p,s.size()*sizeof(T)).wait(); free(p,q);
}
int main(){
  queue q{property::queue::in_order{}};
  VaePerfOptConfig cfg; cfg.precision=VaePrecision::BF16; VaePerfOptXpu opt; std::string err;
  opt.configure(cfg,&err);
  std::vector<uint16_t> hx(8,bf(0.1f)), hw(12,bf(0.2f));
  auto* x=(__hip_bfloat16*)malloc_device(8*2,q); auto* w=(__hip_bfloat16*)malloc_device(12*2,q); auto* y=(__hip_bfloat16*)malloc_device(6*2,q);
  { auto* p=(uint16_t*)malloc_host(8,q); for(int i=0;i<8;i++)p[i]=hx[i]; q.memcpy(x,p,16).wait(); free(p,q);}  
  { auto* p=(uint16_t*)malloc_host(12,q); for(int i=0;i<12;i++)p[i]=hw[i]; q.memcpy(w,p,24).wait(); free(p,q);}  
  size_t wsb=VaePerfOptXpu::linear_workspace_bytes(2,4,3); auto* ws=(char*)malloc_device(wsb,q);
  bool ok=opt.linear_bf16(q,x,2,4,w,3,nullptr,y,&err,ws,wsb);
  q.wait();
  printf("linear nobias ok=%d err=%s\n",(int)ok,err.c_str());
  // conv1d without bias: L=4,C=1,Cout=1,Kw=1
  auto* ci=(__hip_bfloat16*)malloc_device(4*2,q); auto* cw=(__hip_bfloat16*)malloc_device(1*2,q); auto* co=(__hip_bfloat16*)malloc_device(4*2,q);
  { auto* p=(uint16_t*)malloc_host(4,q); for(int i=0;i<4;i++)p[i]=bf(0.5f); q.memcpy(ci,p,8).wait(); free(p,q);}  
  { auto* p=(uint16_t*)malloc_host(1,q); p[0]=bf(0.25f); q.memcpy(cw,p,2).wait(); free(p,q);}  
  size_t wsb2=VaePerfOptXpu::conv1d_workspace_bytes(1,1,4,1,1); auto* ws2=(char*)malloc_device(wsb2,q);
  int oL=0; bool ok2=opt.conv1d_bf16(q,ci,1,1,4,cw,1,1,nullptr,co,oL,&err,ws2,wsb2); q.wait();
  printf("conv1d nobias ok=%d err=%s\n",(int)ok2,err.c_str());
  return 0;
}
