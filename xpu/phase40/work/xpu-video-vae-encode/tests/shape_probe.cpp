// shape_probe.cpp — Phase 32 (item 110): pure host planner/bounds probe.
// Reconstructs the video VAE encoder shape chain from the REAL checkpoint
// tensor shapes (read with the module's detail_safetensors.hpp; no GPU) and
// prints the per-layer output dims + launch/workspace sizes using the SAME
// conv_out_dims/run_conv arguments as src/video_vae_encode_xpu.cpp.  This is
// the static bounds check for shapes that are too slow to run on the CPU
// harness (17x32x32, 17x64x64, 17x512x768 ...).  CPU only.
#include "detail_safetensors.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace xpu_vae;

namespace {
struct Shape {
    std::vector<int64_t> t;
};
std::map<std::string, Shape> g;

const Shape& sh(const std::string& k) { return g.at(k); }

// production formula (phase 33 video_vae_encode_xpu.cpp run_conv, front-only):
//   t_num = in_t + front_t - kt;  out = t_num / stride + 1
// with front_t = kt-1 (causal front, kt-1 zeros + no tail) -> same results as
// phase-14 conv_out_dims (in_t + front_t - kt).  (phase 31's 2*pad_t is fixed.)
bool out_dims(const std::string& wkey, int in_t, int in_h, int in_w, int st_t, int st_h, int st_w,
              int front_t, int pt, int pb, int pl, int pr, int& ot, int& oh, int& ow) {
    const auto& t = sh(wkey).t;
    const int kt = (int)t[2], kh = (int)t[3], kw = (int)t[4];
    const int tn = in_t + front_t - kt;  // phase 33: front-only causal pad
    const int hn = in_h + pt + pb - kh;
    const int wn = in_w + pl + pr - kw;
    if (tn < 0 || hn < 0 || wn < 0) {
        ot = oh = ow = 0;
        return false;
    }
    ot = tn / st_t + 1;
    oh = hn / st_h + 1;
    ow = wn / st_w + 1;
    return true;
}

struct Rec {
    std::string name;
    int c, t, h, w;
    int st_t, st_h, st_w, front_t, pt, pb, pl, pr;
    long long numel;
    int wi;
    int batches;
    std::string k;
};

std::vector<Rec> g_log;
long long g_peak = 0;

void rec(const std::string& name, int c, int t, int h, int w, int st_t, int st_h, int st_w,
         int front_t, int pt, int pb, int pl, int pr, const std::string& k) {
    Rec r;
    r.name = name;
    r.c = c;
    r.t = t;
    r.h = h;
    r.w = w;
    r.st_t = st_t;
    r.st_h = st_h;
    r.st_w = st_w;
    r.front_t = front_t;
    r.pt = pt;
    r.pb = pb;
    r.pl = pl;
    r.pr = pr;
    r.numel = (long long)c * t * h * w;
    r.wi = (int)((long long)c * t * h * w);
    r.batches = r.wi ? (r.wi - 1) / 98304 + 1 : 0;
    r.k = k;
    g_log.push_back(r);
    if (r.numel > g_peak) g_peak = r.numel;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <ckpt> <t> <h> <w> [print-all]\n", argv[0]);
        return 2;
    }
    const bool print_all = argc > 5;
    SafetensorsMmap st;
    std::string err;
    if (!st.open(argv[1], &err)) {
        std::fprintf(stderr, "open failed: %s\n", err.c_str());
        return 3;
    }
    for (const auto& k : st.keys()) {
        const auto& e = st.at(k);
        g[k].t.assign(e.shape.begin(), e.shape.end());
    }
    int in_t = std::atoi(argv[2]), in_h = std::atoi(argv[3]), in_w = std::atoi(argv[4]);
    int num_levels = 6;
    std::vector<int> level_max_blk = {1, 1, 2, 3, 3, 1};
    std::vector<int> space_down = {2, 2, 2, 2, 1, 1};
    std::vector<int> time_down = {1, 2, 2, 1, 1, 1};

    int cur_c = 3, cur_t = in_t, cur_h = in_h, cur_w = in_w;
    // channel consistency: the weight's in_ch must equal the current channel count
    bool chan_ok = true;
    auto RV = [&](const std::string& wkey, int st_t, int st_h, int st_w, int front_t, int pt, int pb,
                  int pl, int pr) -> bool {
        int ot, oh, ow;
        if (!out_dims(wkey, cur_t, cur_h, cur_w, st_t, st_h, st_w, front_t, pt, pb, pl, pr, ot, oh, ow)) {
            std::printf("FAIL dims <0 at %s\n", wkey.c_str());
            return false;
        }
        const auto& t = sh(wkey).t;
        if ((int)t[1] != cur_c) {
            std::printf("CHANNEL MISMATCH at %s: weight expects in_ch=%d but cur_c=%d\n", wkey.c_str(),
                        (int)t[1], cur_c);
            chan_ok = false;
        }
        const int och = (int)t[0];
        rec(wkey, och, ot, oh, ow, st_t, st_h, st_w, front_t, pt, pb, pl, pr, wkey);
        cur_c = och;
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        return true;
    };
    // conv_in
    if (!RV("encoder.conv_in.weight", 1, 1, 1, (int)sh("encoder.conv_in.weight").t[2] - 1,
            (int)sh("encoder.conv_in.weight").t[3] / 2, (int)sh("encoder.conv_in.weight").t[3] / 2,
            (int)sh("encoder.conv_in.weight").t[3] / 2, (int)sh("encoder.conv_in.weight").t[3] / 2))
        return 4;
    for (int lv = 0; lv < num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        for (int bi = 0; bi <= level_max_blk[lv]; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (!g.count(bpre + ".conv1.weight")) {
                if (g.count(bpre + ".nin_shortcut.weight")) {
                    const auto& t = sh(bpre + ".nin_shortcut.weight").t;
                    if (!RV(bpre + ".nin_shortcut.weight", 1, 1, 1, (int)t[2] - 1, 0, 0, 0, 0)) return 4;
                }
                continue;
            }
            const auto& c1 = sh(bpre + ".conv1.weight").t;
            if (!RV(bpre + ".conv1.weight", 1, 1, 1, (int)c1[2] - 1, (int)c1[3] / 2, (int)c1[3] / 2,
                    (int)c1[3] / 2, (int)c1[3] / 2))
                return 4;
            if (g.count(bpre + ".nin_shortcut.weight")) {
                const auto& t = sh(bpre + ".nin_shortcut.weight").t;
                // NOTE: production run_conv passes front_t = kt-1 for nin_shortcut (phase 33)
                if (!RV(bpre + ".nin_shortcut.weight", 1, 1, 1, (int)t[2] - 1, 0, 0, 0, 0)) return 4;
            }
            const auto& c2 = sh(bpre + ".conv2.weight").t;
            if (!RV(bpre + ".conv2.weight", 1, 1, 1, (int)c2[2] - 1, (int)c2[3] / 2, (int)c2[3] / 2,
                    (int)c2[3] / 2, (int)c2[3] / 2))
                return 4;
            rec(bpre + ".out+residual", cur_c, cur_t, cur_h, cur_w, 0, 0, 0, 0, 0, 0, 0, 0, bpre + ".add");
        }
        if (space_down[lv] >= 2 || time_down[lv] > 1) {
            const std::string dpre = lpre + "downsample.conv.";
            if (g.count(dpre + "weight")) {
                const int st_t = time_down[lv];
                const int st_s = space_down[lv];
                const bool space2 = st_s >= 2;
                const int kt = (int)sh(dpre + "weight").t[2];
                const int pb = space2 ? 1 : 0;
                if (!RV(dpre + "weight", st_t, st_s, st_s, kt - 1, 0, pb, 0, pb)) return 4;
            }
        }
    }
    {
        const auto& co = sh("encoder.conv_out.weight").t;
        if (!RV("encoder.conv_out.weight", 1, 1, 1, (int)co[2] - 1, (int)co[3] / 2, (int)co[3] / 2,
                (int)co[3] / 2, (int)co[3] / 2))
            return 4;
    }
    if (g.count("quant_conv.weight")) {
        if (!RV("quant_conv.weight", 1, 1, 1, 0, 0, 0, 0, 0)) return 4;
    }
    // print summary
    long long max_wi = 0;
    int batches = 0;
    long long peak = 0;
    std::string peak_name;
    for (auto& r : g_log) {
        if (r.wi > max_wi) max_wi = r.wi;
        batches += r.batches;
        if (r.numel > peak) {
            peak = r.numel;
            peak_name = r.name;
        }
        if (print_all) {
            std::printf("  %-44s [%d,%d,%d,%d] wi=%d batches=%d\n", r.name.c_str(), r.c, r.t, r.h, r.w, r.wi,
                        r.batches);
        }
    }
    std::printf("shape t=%d h=%d w=%d -> moments out[%d,%d,%d,%d] layers=%zu peak_buf=%lld (%s) max_wi=%lld total_launch_batches=%d channels_consistent=%s\n",
                in_t, in_h, in_w, cur_c, cur_t, cur_h, cur_w, g_log.size(), peak, peak_name.c_str(), max_wi,
                batches, chan_ok ? "yes" : "NO");
    return chan_ok ? 0 : 6;
}
