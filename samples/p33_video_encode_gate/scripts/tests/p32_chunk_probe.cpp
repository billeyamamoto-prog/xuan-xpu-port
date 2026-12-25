// p32_chunk_probe.cpp — Phase 32 (item 110): CPU static chunk/batch audit.
// Enumerates, for a given input shape, every kernel launch for_each_1d would
// submit for the whole video VAE encode (same shape chain and kernel argument
// sequence as src/video_vae_encode_xpu.cpp scalar path) and reports per kernel
// family: number of launches, batches, max global range, total work items,
// and the largest single batch.  Also prints the per-batch ranges of the
// largest group.  CPU only (no GPU, no device code).
#include "detail_safetensors.hpp"
#include "video_vae_encode_xpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace xpu_vae;

namespace {
struct Shape { std::vector<int64_t> t; };
std::map<std::string, Shape> g;
const Shape& sh(const std::string& k) { return g.at(k); }

struct Pending {
    std::string key;
    long long total;      // work-items for this kernel
    int stage;            // 0 conv, 1 gn stats, 2 gn silu, 3 residual, 4 pad
    int c, t, h, w;       // output dims for context
};
std::vector<Pending> g_p;

long long batches(long long total) { return total <= 0 ? 0 : (total + 98303) / 98304; }
long long global_range(long long total, long long cap, long long local) {
    if (total <= 0) return 0;
    long long count = std::min<long long>(cap, total);
    long long g = ((count + local - 1) / local) * local;
    if (g > cap) g = count;  // phase-14 fallback: exact global range
    return g;
}

void emit(const std::string& key, int stage, long long total, int c, int t, int h, int w) {
    g_p.push_back({key, total, stage, c, t, h, w});
}

bool out_dims(const std::string& wkey, int in_t, int in_h, int in_w, int st_t, int st_h, int st_w,
              int front_t, int pt, int pb, int pl, int pr, int& ot, int& oh, int& ow) {
    const auto& t = sh(wkey).t;
    const int kt = (int)t[2], kh = (int)t[3], kw = (int)t[4];
    const int tn = in_t + front_t - kt;  // phase 33: front-only causal pad
    const int hn = in_h + pt + pb - kh;
    const int wn = in_w + pl + pr - kw;
    if (tn < 0 || hn < 0 || wn < 0) { ot = oh = ow = 0; return false; }
    ot = tn / st_t + 1; oh = hn / st_h + 1; ow = wn / st_w + 1;
    return true;
}

struct Stats {
    long long launches = 0, max_global = 0, total_wi = 0, total_batches = 0, over_cap = 0;
    long long conv_l = 0, gn_l = 0, res_l = 0, pad_l = 0;
    long long max_batch_single = 0;
    std::string max_batch_name;
};
Stats g_s;

void count_launches(const std::string& key, int stage, long long total, int c, int t, int h, int w) {
    const long long cap = 98304;
    long long b = batches(total);
    g_s.launches += b;
    g_s.total_batches += b;
    for (long long base = 0; base < total; base += cap) {
        long long count = std::min<long long>(cap, total - base);
        long long global = global_range(count, cap, 256);
        if (global > g_s.max_global) g_s.max_global = global;
        if (global > cap) g_s.over_cap++;
        if (global > g_s.max_batch_single) { g_s.max_batch_single = global; g_s.max_batch_name = key; }
    }
    g_s.total_wi += total;
    if (stage == 0) g_s.conv_l += b;
    else if (stage == 1 || stage == 2) g_s.gn_l += b;
    else if (stage == 3) g_s.res_l += b;
    else g_s.pad_l += b;
    (void)c; (void)t; (void)h; (void)w;
}

// returns nothing; the shape chain mirrors the production forward exactly
bool walk(int in_t, int in_h, int in_w) {
    int cur_c = 3, cur_t = in_t, cur_h = in_h, cur_w = in_w;
    auto conv = [&](const std::string& wkey, int st_t, int st_h, int st_w, int front_t, int pt, int pb,
                    int pl, int pr) -> bool {
        int ot, oh, ow;
        if (!out_dims(wkey, cur_t, cur_h, cur_w, st_t, st_h, st_w, front_t, pt, pb, pl, pr, ot, oh, ow))
            return false;
        const int och = (int)sh(wkey).t[0];
        const long long onum = (long long)och * ot * oh * ow;
        emit(wkey, 0, onum, och, ot, oh, ow);
        count_launches(wkey, 0, onum, och, ot, oh, ow);
        cur_c = och; cur_t = ot; cur_h = oh; cur_w = ow;
        return true;
    };
    auto gn = [&](const std::string& k, int c, int t, int h, int w) {
        count_launches(k + ".stats", 1, (long long)t * 32, c, t, h, w);
        count_launches(k + ".silu", 2, (long long)c * t * h * w, c, t, h, w);
    };
    {
        const auto& t = sh("encoder.conv_in.weight").t;
        const int sp = (int)t[3] / 2;
        if (!conv("encoder.conv_in.weight", 1, 1, 1, (int)t[2] - 1, sp, sp, sp, sp)) return false;
    }
    const std::vector<int> level_max_blk = {1, 1, 2, 3, 3, 1};
    const std::vector<int> space_down = {2, 2, 2, 2, 1, 1};
    const std::vector<int> time_down = {1, 2, 2, 1, 1, 1};
    for (int lv = 0; lv < 6; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        for (int bi = 0; bi <= level_max_blk[lv]; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (!g.count(bpre + ".conv1.weight")) {
                if (g.count(bpre + ".nin_shortcut.weight")) {
                    const auto& t = sh(bpre + ".nin_shortcut.weight").t;
                    if (!conv(bpre + ".nin_shortcut.weight", 1, 1, 1, (int)t[2] - 1, 0, 0, 0, 0)) return false;
                }
                continue;
            }
            gn(bpre + ".norm1", cur_c, cur_t, cur_h, cur_w);
            const auto& c1 = sh(bpre + ".conv1.weight").t;
            if (!conv(bpre + ".conv1.weight", 1, 1, 1, (int)c1[2] - 1, (int)c1[3] / 2, (int)c1[3] / 2,
                      (int)c1[3] / 2, (int)c1[3] / 2)) return false;
            if (g.count(bpre + ".nin_shortcut.weight")) {
                const auto& t = sh(bpre + ".nin_shortcut.weight").t;
                if (!conv(bpre + ".nin_shortcut.weight", 1, 1, 1, (int)t[2] - 1, 0, 0, 0, 0)) return false;
            }
            gn(bpre + ".norm2", cur_c, cur_t, cur_h, cur_w);
            const auto& c2 = sh(bpre + ".conv2.weight").t;
            if (!conv(bpre + ".conv2.weight", 1, 1, 1, (int)c2[2] - 1, (int)c2[3] / 2, (int)c2[3] / 2,
                      (int)c2[3] / 2, (int)c2[3] / 2)) return false;
            count_launches(bpre + ".residual", 3, (long long)cur_c * cur_t * cur_h * cur_w, cur_c, cur_t,
                           cur_h, cur_w);
        }
        if (space_down[lv] >= 2 || time_down[lv] > 1) {
            const std::string dpre = lpre + "downsample.conv.";
            if (g.count(dpre + "weight")) {
                const int st_t = time_down[lv];
                const int st_s = space_down[lv];
                const bool space2 = st_s >= 2;
                const int kt = (int)sh(dpre + "weight").t[2];
                if (!conv(dpre + "weight", st_t, st_s, st_s, kt - 1, 0, space2 ? 1 : 0, 0, space2 ? 1 : 0))
                    return false;
            }
        }
    }
    gn("encoder.norm_out", cur_c, cur_t, cur_h, cur_w);
    {
        const auto& t = sh("encoder.conv_out.weight").t;
        if (!conv("encoder.conv_out.weight", 1, 1, 1, (int)t[2] - 1, (int)t[3] / 2, (int)t[3] / 2,
                  (int)t[3] / 2, (int)t[3] / 2)) return false;
    }
    if (g.count("quant_conv.weight")) {
        if (!conv("quant_conv.weight", 1, 1, 1, 0, 0, 0, 0, 0)) return false;
    }
    std::printf("shape t=%d h=%d w=%d -> out[%d,%d,%d,%d] conv_launches=%lld gn_launches=%lld res_launches=%lld total_launches=%lld total_wi=%lld max_global=%lld over_cap=%lld max_single_batch=%lld (%s)\n",
                in_t, in_h, in_w, cur_c, cur_t, cur_h, cur_w, g_s.conv_l, g_s.gn_l, g_s.res_l, g_s.launches,
                g_s.total_wi, g_s.max_global, g_s.over_cap, g_s.max_batch_single, g_s.max_batch_name.c_str());
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <ckpt> <t> <h> <w>\n", argv[0]);
        return 2;
    }
    SafetensorsMmap st;
    std::string err;
    if (!st.open(argv[1], &err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 3; }
    for (const auto& k : st.keys()) {
        const auto& e = st.at(k);
        g[k].t.assign(e.shape.begin(), e.shape.end());
    }
    return walk(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4])) ? 0 : 4;
}
