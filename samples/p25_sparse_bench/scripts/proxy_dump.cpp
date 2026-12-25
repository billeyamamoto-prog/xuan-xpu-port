// proxy_dump: runs prep only and prints a hash + a few proxy bits, to compare
// the original vs optimized prep (bitwise proxy equality).
#include <sycl/sycl.hpp>
#include "attn_sparse_xpu.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
using namespace sycl; using namespace xpu_sparse_attn;
static std::vector<float> synth(size_t n, uint32_t seed, float amp=1.0f){std::vector<float> v(n);uint32_t x=seed*2654435761u+12345u;for(size_t i=0;i<n;++i){x=x*1664525u+1013904223u;float u=(float)((x>>8)&0xffffff)/16777216.0f;v[i]=amp*(2.0f*u-1.0f);}return v;}
int main(int argc,char**argv){int S=atoi(argv[1]),H=atoi(argv[2]),D=atoi(argv[3]);float topk=atof(argv[4]);
 queue q{property::queue::in_order{}};
 SparseAttnConfig cfg; cfg.D=D; cfg.topk_ratio=topk; cfg.topk_min=4; cfg.topk_cap=64; cfg.sink_kv0=0; cfg.sink_kv1=4; cfg.diagonal=true;
 size_t wsb=sparse_workspace_bytes(S,S,H,cfg);
 int NQ=(S+63)/64, NK=(S+63)/64;
 std::vector<__hip_bfloat16> hq(S*H*D),hk(S*H*D),hv(S*H*D);
 auto f1=synth(S*H*D,7),f2=synth(S*H*D,8),f3=synth(S*H*D,9);
 for(size_t i=0;i<hq.size();++i){hq[i].bits=f32_to_bf16_rne(f1[i]);hk[i].bits=f32_to_bf16_rne(f2[i]);hv[i].bits=f32_to_bf16_rne(f3[i]);}
 auto dq=malloc_device<__hip_bfloat16>(hq.size(),q); auto dk=malloc_device<__hip_bfloat16>(hk.size(),q); auto dv=malloc_device<__hip_bfloat16>(hv.size(),q);
 auto pinq=malloc_host<__hip_bfloat16>(hq.size(),q), pink=malloc_host<__hip_bfloat16>(hk.size(),q), pinv=malloc_host<__hip_bfloat16>(hv.size(),q);
 memcpy(pinq,hq.data(),hq.size()*2); memcpy(pink,hk.data(),hk.size()*2); memcpy(pinv,hv.data(),hv.size()*2);
 q.memcpy(dq,pinq,hq.size()*2); q.memcpy(dk,pink,hk.size()*2); q.memcpy(dv,pinv,hv.size()*2).wait();
 auto ws=malloc_device<char>(wsb,q); q.memset(ws,0,wsb).wait();
 launch_sparse_prep_xpu(q,dq,(int64_t)H*D,dk,(int64_t)H*D,dv,(int64_t)H*D,ws,wsb,S,S,H,cfg); q.wait();
 // layout offsets
 size_t off_proxy=(size_t)H*NQ*D*4+(size_t)H*NK*D*4;
 size_t nproxy=(size_t)H*NQ*NK;
 std::vector<uint16_t> hp(nproxy); auto pinp=malloc_host<uint16_t>(nproxy,q);
 q.memcpy(pinp,(uint16_t*)(ws+off_proxy),nproxy*2).wait(); memcpy(hp.data(),pinp,nproxy*2);
 // hash proxy + count nonzero
 uint64_t h=1469598103934665603ULL; size_t nz=0; for(auto v:hp){h^=v;h*=1099511628211ULL; if(v)++nz;}
 printf("proxy n=%zu nz=%zu hash=%llx first8=",nproxy,nz,(unsigned long long)h);
 for(int i=0;i<8 && i<(int)nproxy;++i) printf("%04x ",hp[i]); printf("\n");
 // q_blk_mean hash + k_blk_mean hash
 size_t noff=(size_t)H*NQ*D+(size_t)H*NK*D; std::vector<float> mf(noff); auto pinm=malloc_host<float>(noff,q);
 q.memcpy(pinm,(float*)ws,noff*4).wait(); memcpy(mf.data(),pinm,noff*4);
 uint64_t h2=1469598103934665603ULL; for(float v:mf){uint32_t u;memcpy(&u,&v,4);h2^=u;h2*=1099511628211ULL;}
 printf("means hash=%llx first=%.6f \n",(unsigned long long)h2,mf[0]); for(int i=0;i<8;++i) printf("m%d=%.6f ",i,mf[i]); printf("\n");
 return 0;}
