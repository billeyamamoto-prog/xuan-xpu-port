// p46_rope_host_test.cpp — phase 46 (item 132): RoPE table planner reference
// check (host C++20, no GPU): compares p6_rope_positions / p6_rope_cos_sin
// against the validated xpu/phase6/p6_layout.py reference (rope_ref.txt:
// 4 lines: cos[11*48], sin[11*48], tcos[3*48], tsin[3*48], generated with the
// owner venv torch + the same inv_freq).
#include "dit_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace xpu_pipeline;

static std::vector<float> read_line(FILE* f) {
    std::vector<float> v;
    if (!f) return v;
    char buf[65536];
    if (!std::fgets(buf, sizeof(buf), f)) return v;
    char* p = buf;
    while (true) {
        char* end = nullptr;
        const float x = std::strtof(p, &end);
        if (end == p) break;
        v.push_back(x);
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\n' || *p == '\0') break;
    }
    return v;
}

int main() {
    FILE* f = std::fopen("/tmp/xuan-xpu-p46/rope_ref.txt", "r");
    if (!f) { std::printf("skip: no rope_ref.txt\n"); return 0; }
    std::vector<std::vector<float>> ref;
    for (int i = 0; i < 4; ++i) ref.push_back(read_line(f));
    std::fclose(f);
    if (ref[0].size() != 528 || ref[2].size() != 144) {
        std::printf("FAIL ref file sizes %zu %zu\n", ref[0].size(), ref[2].size());
        return 1;
    }
    const int text_len = 3, lt = 1, lh = 4, lw = 4, at = 2;
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i)
        inv[i] = 1.0f / std::pow(10000.0f, static_cast<float>(i) / 16.0f);

    P6RoPEPlan plan;
    std::string err;
    if (!p6_rope_positions(text_len, lt, lh, lw, at, &plan, &err)) {
        std::printf("FAIL positions: %s\n", err.c_str());
        return 1;
    }
    if (plan.rows != 11) { std::printf("FAIL rows=%d\n", plan.rows); return 1; }
    std::vector<float> cosf, sinf, tcos, tsin;
    if (!p6_rope_cos_sin(plan.positions, plan.rows, inv.data(), &cosf, &sinf, &err)) {
        std::printf("FAIL cos_sin: %s\n", err.c_str());
        return 1;
    }
    if (!p6_rope_cos_sin(plan.text_positions, plan.text_rows, inv.data(), &tcos, &tsin, &err)) {
        std::printf("FAIL text cos_sin: %s\n", err.c_str());
        return 1;
    }
    if (cosf.size() != 528 || sinf.size() != 528 || tcos.size() != 144 || tsin.size() != 144) {
        std::printf("FAIL sizes %zu %zu %zu %zu\n", cosf.size(), sinf.size(),
                    tcos.size(), tsin.size());
        return 1;
    }
    auto cmpmax = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            const double d = std::fabs((double)a[i] - (double)b[i]);
            if (d > m) m = d;
        }
        return m;
    };
    const double m1 = cmpmax(cosf, ref[0]);
    const double m2 = cmpmax(sinf, ref[1]);
    const double m3 = cmpmax(tcos, ref[2]);
    const double m4 = cmpmax(tsin, ref[3]);
    std::printf("cos maxabs=%.3e sin=%.3e tcos=%.3e tsin=%.3e\n", m1, m2, m3, m4);
    const bool ok = m1 < 1e-6 && m2 < 1e-6 && m3 < 1e-6 && m4 < 1e-6;
    std::printf("%s: p6_rope_positions/p6_rope_cos_sin vs p6_layout.py reference\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
