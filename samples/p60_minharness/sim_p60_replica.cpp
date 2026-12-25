// Phase60 CPU replica (B70 CPU, no GPU): reproduce the p59 device kernel path
// as plain C++ using the same LCG fill as the p59 harness, and compare against
// the host ref_kv_projection (from the p59 dit_perf_opt.cpp).
// Build: g++ -O2 -std=c++20 sim_p59.cpp p59_dit_perf_opt_host.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
using namespace xpu_dit_perf_opt;

static uint64_t g_lcg = 0x9E3779B97F4A7C15ull;
static inline uint32_t lcg_next() {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_lcg >> 33);
}
static inline float lcg_uniform(float lo, float hi) {
    return lo + (hi - lo) * ((float)(lcg_next() >> 8) / 16777216.0f);
}
static float bf16f(__hip_bfloat16 v){ return (float)v; }
static float f16f(__hip_half v){ return (float)v; }
static inline __hip_half to_half(float f){ return (__hip_half)f; }
static inline __hip_bfloat16 to_bf16(float f){ return (__hip_bfloat16)f; }

int main(int argc, char** argv){
    bool fix_rmax = true, fix_v = false;
    for (int i=1;i<argc;++i){ if(!strcmp(argv[i],"--fix-rmax")) fix_rmax=true; if(!strcmp(argv[i],"--no-fix-rmax")) fix_rmax=false; if(!strcmp(argv[i],"--fix-v")) fix_v=true; }
    const int32_t h=kHidden, inner=kInner, ffn=kFfn, qkv=3*inner;
    const int32_t R=1, Sp=64, row_offset=0; (void)ffn;
    std::vector<__hip_bfloat16> h_x(h), h_n1(h), h_n2(h), h_qn(kHeadDim), h_kn(kHeadDim), h_shift(h), h_scale(h);
    for (auto& v: h_x) v=(__hip_bfloat16)lcg_uniform(-2.f,2.f);
    for (auto& v: h_n1) v=(__hip_bfloat16)lcg_uniform(0.5f,1.5f);
    for (auto& v: h_n2) v=(__hip_bfloat16)lcg_uniform(0.5f,1.5f);
    for (auto& v: h_qn) v=(__hip_bfloat16)lcg_uniform(0.5f,1.5f);
    for (auto& v: h_kn) v=(__hip_bfloat16)lcg_uniform(0.5f,1.5f);
    for (auto& v: h_shift) v=(__hip_bfloat16)lcg_uniform(-1.f,1.f);
    for (auto& v: h_scale) v=(__hip_bfloat16)lcg_uniform(-0.5f,0.5f);
    std::vector<int32_t> h_mod_row(R,0);
    std::vector<float> h_cos(R*48), h_sin(R*48);
    for (auto& v: h_cos) v=lcg_uniform(-1.f,1.f);
    for (auto& v: h_sin) v=lcg_uniform(-1.f,1.f);
    std::vector<int8_t> h_wqkv((size_t)qkv*h), h_wfc1((size_t)kFc1Combined*h), h_wfc2((size_t)h*ffn);
    for (auto& v: h_wqkv) v=(int8_t)((int)(lcg_next()%121u)-60);
    for (auto& v: h_wfc1) v=(int8_t)((int)(lcg_next()%121u)-60);
    for (auto& v: h_wfc2) v=(int8_t)((int)(lcg_next()%121u)-60);
    std::vector<float> h_sqkv(qkv), h_sfc1(kFc1Combined), h_sfc2(h);
    for (auto& v: h_sqkv) v=lcg_uniform(0.001f,0.01f);
    for (auto& v: h_sfc1) v=lcg_uniform(0.001f,0.01f);
    for (auto& v: h_sfc2) v=lcg_uniform(0.001f,0.01f);

    DitLayerWeights h_dlw;
    h_dlw.wqkv={h_wqkv.data(), h_sqkv.data(), qkv, h};
    h_dlw.wfc1={h_wfc1.data(), h_sfc1.data(), kFc1Combined, h};
    h_dlw.wfc2={h_wfc2.data(), h_sfc2.data(), h, ffn};
    h_dlw.n1=h_n1.data(); h_dlw.n2=h_n2.data(); h_dlw.qn=h_qn.data(); h_dlw.kn=h_kn.data();
    DitPerfOptConfig cfg; cfg.hidden=h; cfg.inner=inner; cfg.heads=kHeads; cfg.head_dim=kHeadDim; cfg.ffn=ffn; cfg.convrot_group=kConvrotGroup;
    float vscale=0.125f;
    std::vector<__hip_half> rq((size_t)R*inner), rk((size_t)Sp*inner), rv((size_t)Sp*inner);
    std::string err;
    bool rok = ref_kv_projection(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                                 h_cos.data(), h_sin.data(), rq.data(), rk.data(), rv.data(),
                                 R, 8, Sp, row_offset, vscale, cfg, &err);
    std::printf("ref_kv ok=%d err='%s'\n",(int)rok, err.c_str());

    // ---- CPU replica of the p59 device kernel chain ----
    std::vector<int8_t> qi8((size_t)R*h); std::vector<float> qsc(R);
    // prologue p59 (row_max BEFORE convrot!)
    for (int32_t r=0;r<R;++r){
        const __hip_bfloat16* xr=h_x.data()+(size_t)r*h;
        double sq=0; for(int32_t c=0;c<h;++c){float v=bf16f(xr[c]); sq+=(double)v*v;}
        float inv=(float)(1.0/std::sqrt((double)sq/h+1e-5));
        std::vector<float> rb(h); float rmax=0;
        int32_t mr=h_mod_row[r];
        for(int32_t c=0;c<h;++c){float v=bf16f(xr[c]); float nrm=(v*inv)*(float)h_n1[c];
            if(mr>=0){float s=(float)h_scale[mr*h+c], sh=(float)h_shift[mr*h+c]; nrm=nrm*(1.0f+s)+sh;}
            rb[c]=nrm; float m=fabsf(nrm); if(m>rmax) rmax=m;}
        // convrot
        float invg=1.0f/sqrtf((float)kConvrotGroup);
        std::vector<float> gb(kConvrotGroup);
        for(int32_t g0=0; g0<h; g0+=kConvrotGroup){
            int32_t gn=std::min(kConvrotGroup,h-g0);
            for(int32_t j=0;j<gn;++j) gb[j]=rb[g0+j];
            for(int32_t len=1;len<gn;len*=2) for(int32_t i=0;i+2*len<=gn;i+=2*len) for(int32_t j=0;j<len;++j){float a=gb[i+j],b=gb[i+j+len]; gb[i+j]=a+b; gb[i+j+len]=a-b;}
            for(int32_t j=0;j<gn;++j) rb[g0+j]=gb[j]*invg;
        }
        if (fix_rmax) { rmax=0; for(int32_t c=0;c<h;++c){float m=fabsf(rb[c]); if(m>rmax) rmax=m;} }
        float sc=(rmax>0)?rmax/127.0f:1.0f; qsc[r]=sc;
        for(int32_t c=0;c<h;++c){float qv=nearbyintf(rb[c]/sc); qv=std::max(-127.f,std::min(127.f,qv)); qi8[(size_t)r*h+c]=(int8_t)qv;}
    }
    // gemm p59: int64 acc, bf16 output
    std::vector<__hip_bfloat16> qkv_o((size_t)R*qkv);
    for(int32_t n=0;n<qkv;++n){int64_t acc=0; for(int32_t k=0;k<h;++k) acc+=(int64_t)qi8[k]*(int64_t)h_wqkv[(size_t)n*h+k];
        qkv_o[n]=to_bf16((float)acc*qsc[0]*h_sqkv[n]);}
    // rope p59 (with device's vrow[d], where qrow is head-offset)
    std::vector<__hip_half> q_o((size_t)R*inner,0), k_o((size_t)Sp*inner,0), v_o((size_t)Sp*inner,0);
    const int32_t Hh=kHeads, D=kHeadDim, half_rot=kRotDim/2;
    for(int32_t t=0;t<R*Hh;++t){
        int32_t r=t/Hh, hh=t%Hh;
        const __hip_bfloat16* qrow=qkv_o.data()+(size_t)r*qkv+(size_t)hh*D;
        const __hip_bfloat16* krow=qrow+inner; const __hip_bfloat16* vrow=qrow+2*inner;
        size_t orow=row_offset+r;
        double qsq=0,ksq=0; for(int32_t d=0;d<D;++d){qsq+=(double)bf16f(qrow[d])*bf16f(qrow[d]); ksq+=(double)bf16f(krow[d])*bf16f(krow[d]);}
        float qi=(float)(1.0/std::sqrt(qsq/D+1e-5)), ki=(float)(1.0/std::sqrt(ksq/D+1e-5));
        for(int32_t d=0;d<D;++d){
            float qv=bf16f(qrow[d])*qi*bf16f(h_qn[d]); float kv=bf16f(krow[d])*ki*bf16f(h_kn[d]);
            if(d<half_rot){ float c=h_cos[r*half_rot+d], sn=h_sin[r*half_rot+d];
                float q0=qv, q1=bf16f(qrow[d+half_rot])*qi*bf16f(h_qn[d+half_rot]);
                float k0=kv, k1=bf16f(krow[d+half_rot])*ki*bf16f(h_kn[d+half_rot]);
                q_o[(size_t)r*inner+hh*D+d]=to_half(q0*c-q1*sn); k_o[orow*inner+hh*D+d]=to_half(k0*c-k1*sn);
                q_o[(size_t)r*inner+hh*D+d+half_rot]=to_half(q0*sn+q1*c); k_o[orow*inner+hh*D+d+half_rot]=to_half(k0*sn+k1*c);
            } else if(d>=kRotDim){ q_o[(size_t)r*inner+hh*D+d]=to_half(qv); k_o[orow*inner+hh*D+d]=to_half(kv); }
            if (fix_v) v_o[orow*inner+hh*D+d]=to_half(bf16f(qkv_o[(size_t)r*qkv + 2*inner + d])*vscale);
            else v_o[orow*inner+hh*D+d]=to_half(bf16f(vrow[d])*vscale);
        }
    }
    auto cmp=[](const char* nm, const std::vector<__hip_half>& a, const std::vector<__hip_half>& b, int32_t Sp_){
        double num=0,den=0,dot=0,na=0,nb=0,mx=0;
        for(int32_t i=0;i<Sp_;++i) for(int32_t j=0;j<inner;++j){double x=f16f(a[(size_t)i*inner+j]), y=f16f(b[(size_t)i*inner+j]); double d=x-y; num+=d*d; den+=y*y; dot+=x*y; na+=x*x; nb+=y*y; mx=std::max(mx,std::fabs(d));}
        std::printf("%-6s relL2=%.6e maxabs=%.6e cos=%.8f\n", nm, std::sqrt(num/den), mx, dot/std::sqrt(na*nb));
    };
    cmp("KV q", q_o, rq, R); cmp("KV k", k_o, rk, Sp); cmp("KV v", v_o, rv, Sp);
    return 0;
}
