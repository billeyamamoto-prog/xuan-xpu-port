// p32_host_harness.cpp — Phase 32 (item 110): CPU-only harness that runs the
// REAL video VAE encoder forward on the host through the CPU SYCL stub
// (tests/cpu_sycl/sycl/sycl.hpp).  Exercises the real ckpt schema/layout, the
// real kernel bodies (scalar conv, groupnorm stats/silu, pad, residual,
// finalize), the real planner math, and records every kernel launch / device
// access for bounds auditing.
//
// The module's VideoVaeEncoderXpu::load/stage are GPU-dependent (safetensors
// mmap + device copies), so this harness drives the forward through a tiny
// host mirror of encode_tile_moments_device with the same call sequence as
// src/video_vae_encode_xpu.cpp.  The conv/groupnorm kernels themselves are the
// production code (sycl_kernels.cpp).  CPU only.
#include "detail_safetensors.hpp"
#include "sycl_kernels.hpp"
#include "video_vae_encode_xpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace xpu_vae;

namespace {

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

std::map<std::string, HostTensor> g_host;
std::map<std::string, float*> g_dev;
std::vector<std::pair<std::string, size_t>> g_dev_bytes;

const HostTensor& ht(const std::string& k) { return g_host.at(k); }
const float* dv(const std::string& k) { return g_dev.at(k); }
float* dvnull(const std::string& k) {
    auto it = g_dev.find(k);
    return it == g_dev.end() ? nullptr : it->second;
}

bool load_ckpt(const std::string& path, std::string& err) {
    SafetensorsMmap st;
    if (!st.open(path, &err)) return false;
    for (const auto& k : st.keys()) {
        const auto& e = st.at(k);
        HostTensor h;
        h.shape.assign(e.shape.begin(), e.shape.end());
        size_t n = 1;
        for (auto s : h.shape) n *= static_cast<size_t>(s);
        h.data.resize(n);
        for (size_t i = 0; i < n; ++i) h.data[i] = read_f32(e.data, e.dtype, i);
        g_host[k] = std::move(h);
    }
    return true;
}

struct Ctx {
    sycl::queue q;
    int in_channels, base_channels, z_channels, moments_channels;
    int num_levels;
    std::vector<int32_t> level_max_blk;
    std::vector<int32_t> space_down, time_down;
    bool has_quant_conv;
    std::vector<float> latents_mean, latents_std;
    std::vector<float*> owned;
    std::vector<size_t> owned_n;

    float* alloc(size_t n) {
        float* p = static_cast<float*>(sycl::malloc_device(n * sizeof(float), q));
        std::memset(p, 0xA5, n * sizeof(float));  // canary: uninitialised reads show as 0xA5A5A5A5
        owned.push_back(p);
        owned_n.push_back(n);
        return p;
    }
    void free_ptr(float* p) {
        if (!p) return;
        for (size_t i = 0; i < owned.size(); ++i) {
            if (owned[i] == p) {
                sycl::free(p, q);
                owned[i] = owned.back();
                owned.pop_back();
                owned_n[i] = owned_n.back();
                owned_n.pop_back();
                return;
            }
        }
    }
    void free_all() {
        for (float* p : owned) sycl::free(p, q);
        owned.clear();
        owned_n.clear();
    }
};

// out dims exactly as the production run_conv (phase 31 file).
bool conv_out_dims(const HostTensor& hw, int32_t in_t, int32_t in_h, int32_t in_w, int32_t st_t,
                   int32_t st_h, int32_t st_w, int32_t front_t, int32_t pt, int32_t pb, int32_t pl,
                   int32_t pr, int32_t& ot, int32_t& oh, int32_t& ow) {
    const int32_t kt = static_cast<int32_t>(hw.shape[2]);
    const int32_t kh = static_cast<int32_t>(hw.shape[3]);
    const int32_t kw = static_cast<int32_t>(hw.shape[4]);
    const int32_t tn = in_t + front_t - kt;
    const int32_t hn = in_h + pt + pb - kh;
    const int32_t wn = in_w + pl + pr - kw;
    if (tn < 0 || hn < 0 || wn < 0) return false;
    ot = tn / st_t + 1;
    oh = hn / st_h + 1;
    ow = wn / st_w + 1;
    return true;
}

bool run_conv(Ctx& c, const std::string& wkey, const std::string& bkey, int32_t st_t, int32_t st_h,
              int32_t st_w, int32_t front_t, int32_t pt, int32_t pb, int32_t pl, int32_t pr,
              float* in_ptr, int32_t in_t, int32_t in_h, int32_t in_w, float*& out_ptr, int32_t& ot,
              int32_t& oh, int32_t& ow, bool fuse_silu = false) {
    const HostTensor& hw = ht(wkey);
    const int32_t kt = static_cast<int32_t>(hw.shape[2]);
    const int32_t kh = static_cast<int32_t>(hw.shape[3]);
    const int32_t kw = static_cast<int32_t>(hw.shape[4]);
    const int32_t och = static_cast<int32_t>(hw.shape[0]);
    const int32_t ich = static_cast<int32_t>(hw.shape[1]);
    if (!conv_out_dims(hw, in_t, in_h, in_w, st_t, st_h, st_w, front_t, pt, pb, pl, pr, ot, oh, ow))
        return false;
    const int64_t onum = static_cast<int64_t>(och) * ot * oh * ow;
    float* o = c.alloc(static_cast<size_t>(onum));
    if (!o) return false;
    xpu_vae::sycl_kernels::Conv3dSpec spec{dv(wkey), dvnull(bkey), ich, och, kt, kh, kw,
                                           st_t, st_h, st_w, front_t, pt, pb, pl, pr, fuse_silu};
    int32_t ot2 = ot, oh2 = oh, ow2 = ow;
    xpu_vae::sycl_kernels::launch_causal_conv3d(c.q, in_ptr, in_t, in_h, in_w, o, ot2, oh2, ow2, spec);
    out_ptr = o;
    return true;
}

bool gn_silu(Ctx& c, float* in_ptr, int32_t ch, int32_t tt, int32_t hh, int32_t ww,
             const std::string& gkey, const std::string& bkey, float*& out_ptr) {
    const float* gamma = dv(gkey);
    const float* beta = dv(bkey);
    const int64_t jobs = static_cast<int64_t>(tt) * 32;
    float* mean_d = c.alloc(static_cast<size_t>(jobs));
    float* rstd_d = c.alloc(static_cast<size_t>(jobs));
    if (!mean_d || !rstd_d) return false;
    xpu_vae::sycl_kernels::launch_groupnorm_stats(c.q, in_ptr, mean_d, rstd_d, ch, tt, hh, ww, 32, 1e-6f);
    const int64_t out_numel = static_cast<int64_t>(ch) * tt * hh * ww;
    float* o = c.alloc(static_cast<size_t>(out_numel));
    if (!o) return false;
    xpu_vae::sycl_kernels::launch_groupnorm_silu(c.q, in_ptr, gamma, beta, mean_d, rstd_d, o, ch, tt,
                                                 hh, ww, 32);
    c.free_ptr(mean_d);
    c.free_ptr(rstd_d);
    out_ptr = o;
    return true;
}

static void dbg_abs(const char* tag, float* p, int64_t n) {
    if (!std::getenv("P33_DBG_ABS")) return;
    n = std::min<int64_t>(n, 1 << 22);
    std::vector<float> h(static_cast<size_t>(n));
    std::memcpy(h.data(), p, n * sizeof(float));
    float am = 0.0f;
    for (int64_t i = 0; i < n; ++i) am = std::fmax(am, std::fabs(h[i]));
    std::fprintf(stderr, "[dbg] %-34s n=%lld absmax=%.6f first=%.6f\n", tag, (long long)n, am, h.empty() ? 0.0f : h[0]);
}

// The exact call sequence of video_vae_encode_xpu.cpp::encode_tile_moments_device
// (scalar path: fp_conv3d, oneDNN and XMX all false).
bool encode_tile(Ctx& c, float* din, int32_t in_t, int32_t in_h, int32_t in_w, float*& out_mom,
                 int32_t& mc, int32_t& mt, int32_t& mh, int32_t& mw) {
    int32_t cur_t = in_t, cur_h = in_h, cur_w = in_w, cur_c = c.in_channels;
    float* cur = din;
    {
        float* nxt = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        // conv_in: k=3, front pad kt-1=2, spatial pad sp=(kt)/2=1
        const int32_t kt = static_cast<int32_t>(ht("encoder.conv_in.weight").shape[2]);
        const int32_t sp = static_cast<int32_t>(ht("encoder.conv_in.weight").shape[3]) / 2;
        if (!run_conv(c, "encoder.conv_in.weight", "encoder.conv_in.bias", 1, 1, 1, kt - 1, sp, sp, sp,
                      sp, cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow))
            return false;
        c.free_ptr(cur);
        cur = nxt;
        cur_c = c.base_channels;
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("conv_in", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }
    for (int32_t lv = 0; lv < c.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = c.level_max_blk[static_cast<size_t>(lv)];
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (g_host.count(bpre + ".conv1.weight") == 0) {
                if (g_host.count(bpre + ".nin_shortcut.weight")) {
                    float* nxt = nullptr;
                    int32_t ot = 0, oh = 0, ow = 0;
                    const HostTensor& hw = ht(bpre + ".nin_shortcut.weight");
                    const int32_t kt = static_cast<int32_t>(hw.shape[2]);
                    if (!run_conv(c, bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1,
                                  1, kt - 1, 0, 0, 0, 0, cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow))
                        return false;
                    c.free_ptr(cur);
                    cur = nxt;
                    cur_c = static_cast<int32_t>(hw.shape[0]);
                    cur_t = ot;
                    cur_h = oh;
                    cur_w = ow;
                }
                continue;
            }
            const HostTensor& c1w = ht(bpre + ".conv1.weight");
            const int32_t out_c = static_cast<int32_t>(c1w.shape[0]);
            float* h1 = nullptr;
            if (!gn_silu(c, cur, cur_c, cur_t, cur_h, cur_w, bpre + ".norm1.weight",
                         bpre + ".norm1.bias", h1))
                return false;
            float* h2 = nullptr;
            int32_t ot = 0, oh = 0, ow = 0;
            {
                const int32_t kt = static_cast<int32_t>(c1w.shape[2]);
                const int32_t sp = static_cast<int32_t>(c1w.shape[3]) / 2;
                if (!run_conv(c, bpre + ".conv1.weight", bpre + ".conv1.bias", 1, 1, 1, kt - 1, sp, sp,
                              sp, sp, h1, cur_t, cur_h, cur_w, h2, ot, oh, ow))
                    return false;
                dbg_abs((bpre + ".conv1").c_str(), h2, static_cast<int64_t>(out_c) * ot * oh * ow);
            }
            const int32_t t2 = ot, h2d = oh, w2d = ow;
            float* shortcut = cur;
            int32_t st_t = cur_t, st_h = cur_h, st_w = cur_w;
            if (g_host.count(bpre + ".nin_shortcut.weight")) {
                float* sc = nullptr;
                int32_t o1 = 0, o2 = 0, o3 = 0;
                const HostTensor& shw = ht(bpre + ".nin_shortcut.weight");
                if (!run_conv(c, bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1, 1,
                              static_cast<int32_t>(shw.shape[2]) - 1, 0, 0, 0, 0, cur, cur_t, cur_h,
                              cur_w, sc, o1, o2, o3))
                    return false;
                dbg_abs((bpre + ".nin").c_str(), sc, static_cast<int64_t>(shw.shape[0]) * o1 * o2 * o3);
                shortcut = sc;
                st_t = o1;
                st_h = o2;
                st_w = o3;
            }
            float* h3 = nullptr;
            if (!gn_silu(c, h2, out_c, t2, h2d, w2d, bpre + ".norm2.weight", bpre + ".norm2.bias", h3))
                return false;
            float* h4 = nullptr;
            int32_t q1 = 0, q2 = 0, q3 = 0;
            {
                const HostTensor& c2w = ht(bpre + ".conv2.weight");
                const int32_t kt = static_cast<int32_t>(c2w.shape[2]);
                const int32_t sp = static_cast<int32_t>(c2w.shape[3]) / 2;
                if (!run_conv(c, bpre + ".conv2.weight", bpre + ".conv2.bias", 1, 1, 1, kt - 1, sp, sp,
                              sp, sp, h3, t2, h2d, w2d, h4, q1, q2, q3))
                    return false;
            }
            c.free_ptr(h1);
            c.free_ptr(h2);
            c.free_ptr(h3);
            const int64_t numel = static_cast<int64_t>(out_c) * q1 * q2 * q3;
            if (shortcut == cur && st_t == q1 && st_h == q2 && st_w == q3) {
                xpu_vae::sycl_kernels::launch_add_residual(c.q, h4, shortcut, numel);
            } else {
                if (st_t * st_h * st_w != q1 * q2 * q3) return false;
                float* sum = c.alloc(static_cast<size_t>(numel));
                if (!sum) return false;
                std::memcpy(sum, h4, static_cast<size_t>(numel) * sizeof(float));
                xpu_vae::sycl_kernels::launch_add_residual(c.q, sum, shortcut, numel);
                h4 = sum;
            }
            if (shortcut != cur) c.free_ptr(shortcut);
            c.free_ptr(cur);
            cur = h4;
            dbg_abs(bpre.c_str(), cur, numel);
            cur_c = out_c;
            cur_t = q1;
            cur_h = q2;
            cur_w = q3;
            // canary check after residual: a 0xA5A5A5A5 value signals uninitialised output
            {
                std::vector<float> chk(static_cast<size_t>(cur_c) * cur_t * cur_h * cur_w);
                c.q.memcpy(chk.data(), cur, chk.size() * sizeof(float));
                size_t bad = 0;
                for (float v : chk) {
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    if (u == 0xA5A5A5A5u) bad++;
                }
                if (bad) std::printf("  !! canary: %zu uninitialised values after %s\n", bad, bpre.c_str());
            }
        }
        if (c.space_down[static_cast<size_t>(lv)] >= 2 || c.time_down[static_cast<size_t>(lv)] > 1) {
            const std::string dpre = lpre + "downsample.conv.";
            if (g_host.count(dpre + "weight")) {
                const int32_t st_t = c.time_down[static_cast<size_t>(lv)];
                const int32_t st_s = c.space_down[static_cast<size_t>(lv)];
                const bool space2 = (st_s >= 2);
                const int32_t kt = static_cast<int32_t>(ht(dpre + "weight").shape[2]);
                const int32_t front_t = kt - 1;
                const int32_t pt = 0, pb = space2 ? 1 : 0, pl = 0, pr = space2 ? 1 : 0;
                float* nxt = nullptr;
                int32_t ot = 0, oh = 0, ow = 0;
                if (!run_conv(c, dpre + "weight", dpre + "bias", st_t, st_s, st_s, front_t, pt, pb, pl,
                              pr, cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow))
                    return false;
                c.free_ptr(cur);
                cur = nxt;
                cur_c = static_cast<int32_t>(ht(dpre + "weight").shape[0]);
                cur_t = ot;
                cur_h = oh;
                cur_w = ow;
                dbg_abs(dpre.c_str(), cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
            }
        }
    }
    {
        float* n1 = nullptr;
        float* norm_in_ptr = cur;
        if (!gn_silu(c, cur, cur_c, cur_t, cur_h, cur_w, "encoder.norm_out.weight",
                     "encoder.norm_out.bias", n1))
            return false;
        c.free_ptr(norm_in_ptr);
        float* n2 = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        const HostTensor& co = ht("encoder.conv_out.weight");
        const int32_t kt = static_cast<int32_t>(co.shape[2]);
        const int32_t sp = static_cast<int32_t>(co.shape[3]) / 2;
        if (!run_conv(c, "encoder.conv_out.weight", "encoder.conv_out.bias", 1, 1, 1, kt - 1, sp, sp,
                      sp, sp, n1, cur_t, cur_h, cur_w, n2, ot, oh, ow))
            return false;
        c.free_ptr(n1);
        cur = n2;
        cur_c = static_cast<int32_t>(co.shape[0]);
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("conv_out", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }
    if (c.has_quant_conv) {
        float* n3 = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv(c, "quant_conv.weight", "quant_conv.bias", 1, 1, 1, 0, 0, 0, 0, 0, cur, cur_t,
                      cur_h, cur_w, n3, ot, oh, ow))
            return false;
        c.free_ptr(cur);
        cur = n3;
        cur_c = static_cast<int32_t>(ht("quant_conv.weight").shape[0]);
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("quant_conv", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }
    out_mom = cur;
    mc = cur_c;
    mt = cur_t;
    mh = cur_h;
    mw = cur_w;
    return true;
}

bool prepare(const std::string& ckpt, Ctx& c) {
    std::string err;
    if (!load_ckpt(ckpt, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return false;
    }
    c.in_channels = 3;
    c.base_channels = 128;
    c.z_channels = 24;
    c.moments_channels = 48;
    c.num_levels = 6;
    c.level_max_blk = {1, 1, 2, 3, 3, 1};
    c.space_down = {2, 2, 2, 2, 1, 1};
    c.time_down = {1, 2, 2, 1, 1, 1};
    c.has_quant_conv = g_host.count("quant_conv.weight") > 0;
    for (auto& kv : g_host) {
        float* d = static_cast<float*>(sycl::malloc_device(kv.second.data.size() * sizeof(float), c.q));
        std::memcpy(d, kv.second.data.data(), kv.second.data.size() * sizeof(float));
        g_dev[kv.first] = d;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <ckpt> <t> <h> <w>\n", argv[0]);
        return 2;
    }
    const std::string ckpt = argv[1];
    const int T = std::atoi(argv[2]), H = std::atoi(argv[3]), W = std::atoi(argv[4]);
    Ctx c;
    if (!prepare(ckpt, c)) return 3;
    std::printf("ckpt loaded: %zu tensors, levels=%d\n", g_host.size(), c.num_levels);

    // input [3,T,H,W]: deterministic values that the torch oracle reproduces
    // (x = -2 + 4 * frac((i*7 + 1) / 101) — see p32_oracle.py make_input).
    std::vector<float> in(static_cast<size_t>(3) * T * H * W);
    for (size_t i = 0; i < in.size(); ++i) {
        const double frac = static_cast<double>((i * 7 + 1) % 101) / 101.0;
        in[i] = static_cast<float>(-2.0 + 4.0 * frac);
    }
    float* din = c.alloc(in.size());
    std::memcpy(din, in.data(), in.size() * sizeof(float));

    auto t0 = std::chrono::steady_clock::now();
    float* mom = nullptr;
    int32_t mc = 0, mt = 0, mh = 0, mw = 0;
    const bool ok = encode_tile(c, din, T, H, W, mom, mc, mt, mh, mw);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto& st = cpu_audit::st();
    if (!ok) {
        std::printf("encode FAILED\n");
        std::printf("AUDIT violations=%zu untracked=%zu launches=%zu\n", st.violations, st.untracked, st.launches);
        for (auto& m : st.messages) std::printf("  %s\n", m.c_str());
        return 4;
    }
    std::vector<float> out(static_cast<size_t>(mc) * mt * mh * mw);
    c.q.memcpy(out.data(), mom, out.size() * sizeof(float));
    double amax = 0;
    bool finite = true;
    size_t nans = 0;
    for (float v : out) {
        if (!std::isfinite(v)) {
            finite = false;
            nans++;
        }
        amax = std::fmax(amax, std::fabs((double)v));
    }
    // normalized-latent slice (mean half, z=24) for a quick sanity value
    double slice_absmax = 0;
    if (mc >= 48) {
        for (int ch = 0; ch < 24; ++ch) {
            const float* src = out.data() + (size_t)ch * mt * mh * mw;
            for (size_t i = 0; i < (size_t)mt * mh * mw; ++i)
                slice_absmax = std::fmax(slice_absmax, std::fabs((double)src[i]));
        }
    }
    std::printf("CPU encode t=%d h=%d w=%d -> moments[%d,%d,%d,%d] ms=%.1f finite=%s nans=%zu absmax=%.4f mean_half_absmax=%.4f\n",
                T, H, W, mc, mt, mh, mw, ms, finite ? "yes" : "NO", nans, amax, slice_absmax);
    std::printf("LAUNCH AUDIT: launches=%zu total_work_items=%zu max_global=%zu over_98304=%zu\n",
                st.launches, st.total_work_items, st.max_global, st.work_items_over_cap);
    std::printf("ACCESS AUDIT: accesses=%zu violations=%zu untracked=%zu\n", st.accesses.size(),
                st.violations, st.untracked);
    for (auto& m : st.messages) std::printf("  %s\n", m.c_str());
    // optional JSON dump for the CPU oracle comparison: --out-json <path>
    if (const char* jp = std::getenv("P32_JSON_OUT")) {
        FILE* jf = std::fopen(jp, "wb");
        if (jf) {
            std::fprintf(jf, "{\"out\": [%d,%d,%d,%d], \"values\": [", mc, mt, mh, mw);
            for (size_t i = 0; i < out.size(); ++i)
                std::fprintf(jf, "%s%.9g", i ? ", " : "", out[i]);
            std::fprintf(jf, "], \"absmax\": %.6f, \"finite\": %s}\n", amax,
                         finite ? "true" : "false");
            std::fclose(jf);
        }
    }
    c.free_all();
    return (st.violations || !finite) ? 5 : 0;  // untracked READS are advisory (see cpu_sycl stub)
}
