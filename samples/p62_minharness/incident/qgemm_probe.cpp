// Probe: replicate the p61 GEMM kernel pattern exactly (1 WG per output, wg=64,
// SLM int64 tree reduce, group_barrier(item.get_group())) on a tiny problem,
// and also with different local sizes, to see if the pattern itself is sound.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
int main(){
  sycl::queue q{sycl::property::queue::in_order()};
  const int R=1, N=21504, K=5376;
  std::vector<int8_t> hA(K); std::vector<int8_t> hW((size_t)N*K); std::vector<float> hS(N);
  for (int i=0;i<K;++i) hA[i]=(int8_t)((i*37)%121-60);
  for (size_t i=0;i<hW.size();++i) hW[i]=(int8_t)((i*13)%121-60);
  for (int i=0;i<N;++i) hS[i]=0.001f+0.009f*(float)((i*7)%100)/100.f;
  int8_t* dA=sycl::malloc_device<int8_t>(K,q); int8_t* dW=sycl::malloc_device<int8_t>((size_t)N*K,q);
  float* dS=sycl::malloc_device<float>(N,q); __hip:; 
  using bf=sycl::ext::oneapi::bfloat16; bf* dO=sycl::malloc_device<bf>((size_t)N,q);
  q.memcpy(dA,hA.data(),K).wait(); q.memcpy(dW,hW.data(),hW.size()).wait(); q.memcpy(dS,hS.data(),N*4).wait();
  const float* ds_ptr=hS.data();
  const size_t wg_size=64;
  const int64_t total=(int64_t)R*N;
  const size_t groups=(size_t)((total+(int64_t)wg_size-1)/(int64_t)wg_size);
  q.submit([&](sycl::handler& h){
    sycl::local_accessor<int64_t,1> red(sycl::range<1>(wg_size), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups*wg_size), sycl::range<1>(wg_size)),
      [=](sycl::nd_item<1> item){
        const size_t out=item.get_global_id()[0]/wg_size;
        const size_t lane=item.get_local_id()[0];
        if (out>=(size_t)total) return;
        const int32_t n=(int32_t)(out % (size_t)N);
        const float bs=ds_ptr[n];
        const int8_t* ar=dA; const int8_t* wr=dW+(size_t)n*K;
        int64_t acc=0;
        for (int32_t k=(int32_t)lane;k<K;k+=(int32_t)wg_size) acc+=(int64_t)ar[k]*(int64_t)wr[k];
        int64_t* s=red.get_pointer();
        s[lane]=acc;
        sycl::group_barrier(item.get_group());
        for (size_t stride=wg_size/2; stride>0; stride>>=1){ if (lane<stride) s[lane]+=s[lane+stride]; sycl::group_barrier(item.get_group()); }
        if (lane==0) dO[out]=(sycl::ext::oneapi::bfloat16)((float)s[0]*bs);
      });
  });
  q.wait();
  std::vector<sycl::ext::oneapi::bfloat16> hO((size_t)N); q.memcpy(hO.data(), dO, (size_t)N*2).wait();
  int bad=0; double num=0,den=0;
  for (int n=0;n<N;++n){ int64_t a=0; for(int k=0;k<K;++k) a+=(int64_t)hA[k]*(int64_t)hW[(size_t)n*K+k];
    float ref=(float)((sycl::ext::oneapi::bfloat16)((float)a*hS[n])); float got=(float)hO[n];
    if (std::isnan(got)||std::fabs(got-ref)>1e-2f*std::max(1.f,std::fabs(ref))) ++bad; num+=(got-ref)*(got-ref); den+=ref*ref; }
  std::printf("probe: N=%d bad=%d relL2=%.6e got[0..3]=%.4f %.4f %.4f %.4f\n", N, bad, std::sqrt(num/den), (float)hO[0],(float)hO[1],(float)hO[2],(float)hO[3]);
  return 0;
}
