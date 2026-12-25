// p15_kunit.cpp — tiny unit probe of individual SYCL kernels vs torch reference values (debug).
// Usage: p15_kunit upsample|lowpass|snake <in.bin> <out.bin> --filter f.bin | --alpha a.bin --beta b.bin
// Input format: "<dims>\n" + f32.  Only used for phase-15 kernel debugging.
#include "sycl_kernels.hpp"
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
namespace {
std::vector<float> rd(const std::string& p, std::vector<int64_t>& dims) {
    std::ifstream f(p, std::ios::binary);
    std::string line; std::getline(f, line);
    dims.clear(); const char* s = line.c_str(); char* e = nullptr;
    while (*s) { long long v = std::strtoll(s, &e, 10); if (e == s) break; dims.push_back(v); s = e; }
    size_t n = 1; for (auto d : dims) n *= (size_t)d;
    std::vector<float> v(n); f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4)); return v;
}
}
int main(int argc, char** argv) {
    std::string cmd = argv[1];
    std::vector<int64_t> di; std::vector<float> x = rd(argv[2], di);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    float* dx = sycl::malloc_device<float>(x.size(), q);
    q.memcpy(dx, x.data(), x.size()*4).wait();
    std::vector<float> out;
    std::vector<int64_t> od;
    if (cmd == "upsample") {
        std::vector<int64_t> df; std::vector<float> f = rd(argv[4], df);
        float* dxy = sycl::malloc_device<float>(x.size()*2, q);
        float* dfilt = sycl::malloc_device<float>(f.size(), q);
        q.memcpy(dfilt, f.data(), f.size()*4).wait();
        xpu_av_vd::kernels::launch_kaiser_upsample(q, dx, dfilt, dxy, (int)di[0], (int)di[1], (int)di[2], 2, 12);
        q.wait();
        out.resize(x.size()*2);
        q.memcpy(out.data(), dxy, out.size()*4).wait();
        od = {di[0], di[1], di[2]*2};
    } else if (cmd == "lowpass") {
        std::vector<int64_t> df; std::vector<float> f = rd(argv[4], df);
        float* dxy = sycl::malloc_device<float>(x.size()/2, q);
        float* dfilt = sycl::malloc_device<float>(f.size(), q);
        q.memcpy(dfilt, f.data(), f.size()*4).wait();
        xpu_av_vd::kernels::launch_kaiser_lowpass(q, dx, dfilt, dxy, (int)di[0], (int)di[1], (int)di[2], 2, 12);
        q.wait();
        out.resize(x.size()/2);
        q.memcpy(out.data(), dxy, out.size()*4).wait();
        od = {di[0], di[1], di[2]/2};
    } else if (cmd == "conv1d") {
        // args: in out weight [bias]; dims from file: [B,C,L] for in; w [Cout,Cin,K]
        std::vector<int64_t> dw; std::vector<float> w = rd(argv[4], dw);
        std::vector<int64_t> db; std::vector<float> b; bool has_b = argc > 5;
        if (has_b) b = rd(argv[5], db);
        int32_t kd = (int32_t)dw[2];
        int32_t stride = 1, pad = (kd - 1) / 2, dil = 1;
        const int64_t L_in = di.size() > 3 ? di[3] : di[2];
        int32_t L_out = (int32_t)((L_in + 2 * pad - dil * (kd - 1) - 1) / stride + 1);
        float* dxy = sycl::malloc_device<float>((size_t)di[0] * di[1] * L_out, q);
        float* dw_dev = sycl::malloc_device<float>(w.size(), q); q.memcpy(dw_dev, w.data(), w.size()*4).wait();
        float* db_dev = nullptr; if (has_b) { db_dev = sycl::malloc_device<float>(b.size(), q); q.memcpy(db_dev, b.data(), b.size()*4).wait(); }
        xpu_av_vd::kernels::launch_conv1d(q, dx, dw_dev, db_dev, dxy, (int)di[0], (int)di[1], (int)dw[0], (int)L_in, kd, stride, pad, dil);
        q.wait(); out.resize((size_t)di[0]*di[1]*L_out); q.memcpy(out.data(), dxy, out.size()*4).wait();
        od = {di[0], di[1], L_out};
    } else if (cmd == "attn_causal") {
        // x: qkv [T, 3*H*D] -> head_out [T, H*D]; args: H D
        int H = std::atoi(argv[4]); int D = std::atoi(argv[5]);
        float* dout = sycl::malloc_device<float>((size_t)di[0] * H * D, q);
        xpu_av_vd::kernels::launch_attn_causal(q, dx, dout, (int)di[0], H, D);
        q.wait(); out.resize((size_t)di[0]*H*D); q.memcpy(out.data(), dout, out.size()*4).wait();
        od = {di[0], (int64_t)H*D};
    } else if (cmd == "snake") {
        std::vector<int64_t> da; std::vector<float> a = rd(argv[4], da);
        std::vector<int64_t> db; std::vector<float> b = rd(argv[5], db);
        float* da_dev = sycl::malloc_device<float>(a.size(), q); float* db_dev = sycl::malloc_device<float>(b.size(), q);
        q.memcpy(da_dev, a.data(), a.size()*4).wait(); q.memcpy(db_dev, b.data(), b.size()*4).wait();
        float* dxy = sycl::malloc_device<float>(x.size(), q);
        xpu_av_vd::kernels::launch_snake_beta(q, dx, da_dev, db_dev, dxy, (int)di[0], (int)di[1], (int)di[2]);
        q.wait(); out.resize(x.size()); q.memcpy(out.data(), dxy, out.size()*4).wait();
        od = di;
    }
    std::ofstream f(argv[3], std::ios::binary);
    char hdr[128]; int hn = 0;
    for (size_t k = 0; k < od.size(); ++k) hn += std::snprintf(hdr + hn, sizeof(hdr) - (size_t)hn, "%s%lld", k ? " " : "", (long long)od[k]);
    hdr[hn++] = '\n';
    f.write(hdr, hn); f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)(out.size()*4));
    return 0;
}
