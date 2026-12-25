#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
using namespace sycl;
using namespace xpu_dit_perf_opt;
static long long mism_i8(const std::vector<int8_t>& a, const std::vector<int8_t>& b, int* md) {
    long long m=0; int d0=0;
    for (size_t i=0;i<a.size();++i){ int d=std::abs((int)a[i]-(int)b[i]); if(d){++m;d0=std::max(d0,d);} }
    if(md)*md=d0; return m;
}
int main(int argc,char**argv){
    const int R=atoi(argv[1]); const int K=5376, G=256, ffn=14336, hidden=5376;
    try {
        queue q{aspect_selector(aspect::cpu)};
        std::mt19937 rng(23); std::uniform_real_distribution<float> ud(-1.5f,1.5f);
        // compact epilogue (bf16 in) parity
        {
            std::vector<__hip_bfloat16> hfc((size_t)R*2*ffn);
            for (auto& v: hfc) v=(__hip_bfloat16)(ud(rng)*3.0f);
            auto* dfc=malloc_device<__hip_bfloat16>((size_t)R*2*ffn,q);
            auto* q1=malloc_device<int8_t>((size_t)R*ffn,q);
            auto* q2=malloc_device<int8_t>((size_t)R*ffn,q);
            auto* s1=malloc_device<float>(R,q); auto* s2=malloc_device<float>(R,q);
            q.memcpy(dfc,hfc.data(),hfc.size()*2).wait();
            unsetenv("P71_OPT_PAR");
            detail_kernels::launch_fused_mlp_epilogue_tile_bf16in_compact(q,dfc,q1,s1,R,hidden,ffn,G).wait();
            setenv("P71_OPT_PAR","1",1);
            detail_kernels::launch_fused_mlp_epilogue_tile_bf16in_compact(q,dfc,q2,s2,R,hidden,ffn,G).wait();
            q.wait();
            std::vector<int8_t> p1((size_t)R*ffn),p2((size_t)R*ffn);
            q.memcpy(p1.data(),q1,p1.size()).wait(); q.memcpy(p2.data(),q2,p2.size()).wait();
            int md=0; long long m=mism_i8(p1,p2,&md);
            std::printf("EPILOGUE-COMPACT-bf16in R=%d: int8 mismatches=%lld / %zu maxdiff=%d\n",R,m,p1.size(),md);
            free(dfc,q); free(q1,q); free(q2,q); free(s1,q); free(s2,q);
        }
        // p67 prologue (full rowbuf) parity
        {
            std::vector<__hip_bfloat16> hx((size_t)R*K), hw(K), hs((size_t)4*K), hsc((size_t)4*K);
            for (auto& v: hx) v=(__hip_bfloat16)ud(rng);
            for (auto& v: hw) v=(__hip_bfloat16)(0.5f+ud(rng)*0.1f);
            for (auto& v: hs) v=(__hip_bfloat16)ud(rng);
            for (auto& v: hsc) v=(__hip_bfloat16)ud(rng);
            std::vector<int32_t> hmod(R); for(int r=0;r<R;++r) hmod[r]=r;
            auto* dx=malloc_device<__hip_bfloat16>((size_t)R*K,q);
            auto* dw=malloc_device<__hip_bfloat16>(K,q);
            auto* ds=malloc_device<__hip_bfloat16>((size_t)4*K,q);
            auto* dsc=malloc_device<__hip_bfloat16>((size_t)4*K,q);
            auto* dm=malloc_device<int32_t>(R,q);
            auto* q1=malloc_device<int8_t>((size_t)R*K,q);
            auto* q2=malloc_device<int8_t>((size_t)R*K,q);
            auto* s1=malloc_device<float>(R,q); auto* s2=malloc_device<float>(R,q);
            q.memcpy(dx,hx.data(),hx.size()*2).wait(); q.memcpy(dw,hw.data(),K*2).wait();
            q.memcpy(ds,hs.data(),hs.size()*2).wait(); q.memcpy(dsc,hsc.data(),hsc.size()*2).wait();
            q.memcpy(dm,hmod.data(),R*4).wait();
            unsetenv("P71_OPT_PAR");
            detail_kernels::launch_fused_prologue_tile(q,dx,q1,s1,dw,ds,dsc,dm,0,nullptr,R,K,G,1e-5f).wait();
            setenv("P71_OPT_PAR","1",1);
            detail_kernels::launch_fused_prologue_tile(q,dx,q2,s2,dw,ds,dsc,dm,0,nullptr,R,K,G,1e-5f).wait();
            q.wait();
            std::vector<int8_t> p1((size_t)R*K),p2((size_t)R*K);
            q.memcpy(p1.data(),q1,p1.size()).wait(); q.memcpy(p2.data(),q2,p2.size()).wait();
            int md=0; long long m=mism_i8(p1,p2,&md);
            std::printf("PROLOGUE-P67 R=%d: int8 mismatches=%lld / %zu maxdiff=%d\n",R,m,p1.size(),md);
            free(dx,q); free(dw,q); free(ds,q); free(dsc,q); free(dm,q); free(q1,q); free(q2,q); free(s1,q); free(s2,q);
        }
        return 0;
    } catch (std::exception& e) { std::printf("EXCEPTION: %s\n", e.what()); return 2; }
}
