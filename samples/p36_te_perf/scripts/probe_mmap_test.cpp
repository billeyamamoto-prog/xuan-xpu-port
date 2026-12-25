// probe_mmap_test.cpp — Phase 36 CPU-only verification of the mmap
// SafetensorsView:  (1) probe succeeds on the real 27 GB TE file, (2) tensor
// payloads read through the mmap path hash-match an independent Python pread
// (TE_SPOT=key:hex,key:hex), (3) host RSS stays small (no 27 GB copy).
//
// Build (host, stub SYCL): g++ -O2 -std=c++20 -I hoststub -I work/include ...
// Run:  probe_mmap_test <te.safetensors>
#include "qwen3vl_encoder_xpu.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// Minimal FNV-1a 64 (hex compare against python-side fnv too).
static unsigned long long fnv64(const uint8_t* p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static long long rss_kb(const char* field) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(field, 0) == 0) {
            const size_t c = line.find(':');
            if (c != std::string::npos) return std::atoll(line.c_str() + c + 1);
        }
    }
    return -1;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <te.safetensors>\n", argv[0]); return 2; }
    const std::string path = argv[1];
    std::printf("[mmap] rss before probe: %lld kB (hwm %lld kB)\n", rss_kb("VmRSS"), rss_kb("VmHWM"));
    xpu_qwen3vl::Qwen3VLEncoderXpu te;
    std::string err = "<unset>";
    auto t0 = std::chrono::steady_clock::now();
    bool ok = te.open_and_probe(path, &err);
    auto t1 = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[mmap] probe ok=%d err=[%s] time=%.3f s mmap_used=%d\n", (int)ok, err.c_str(), dt,
                (int)te.mmap_used());
    std::printf("[mmap] rss after probe:  %lld kB (hwm %lld kB)\n", rss_kb("VmRSS"), rss_kb("VmHWM"));
    if (!ok) return 4;
    const auto& c = te.config();
    std::printf("[mmap] layers=%d hidden=%d q=%d kv=%d inter=%d heads=%d kvh=%d hd=%d vocab=%d gs=%d mode=%s\n",
                c.num_hidden_layers, c.hidden_size, c.q_dim, c.kv_dim, c.intermediate_size,
                c.num_heads, c.num_kv_heads, c.head_dim, c.vocab_size, c.convrot_groupsize,
                c.te_output_mode.c_str());
    // spot-check tensor payload hashes (TE_SPOT=key:fnvhex[,...])
    if (const char* spot = std::getenv("TE_SPOT")) {
        std::string s(spot);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t e = s.find(',', pos);
            if (e == std::string::npos) e = s.size();
            std::string item = s.substr(pos, e - pos);
            const size_t col = item.rfind(':');
            if (col != std::string::npos) {
                const std::string key = item.substr(0, col);
                const std::string want = item.substr(col + 1);
                std::vector<uint8_t> buf;
                auto r0 = std::chrono::steady_clock::now();
                bool rok = te.read_tensor_bytes(key, buf);
                auto r1 = std::chrono::steady_clock::now();
                if (rok) {
                    char hex[32];
                    std::snprintf(hex, sizeof(hex), "%016llx", fnv64(buf.data(), buf.size()));
                    std::printf("[spot] %s n=%zu fnv=%s want=%s %s time=%.3f s\n", key.c_str(),
                                buf.size(), hex, want.c_str(), want == hex ? "MATCH" : "MISMATCH",
                                std::chrono::duration<double>(r1 - r0).count());
                } else {
                    std::printf("[spot] %s READ-FAILED\n", key.c_str());
                }
            }
            pos = e + 1;
        }
    }
    std::printf("[mmap] rss after:        %lld kB (hwm %lld kB)\n", rss_kb("VmRSS"), rss_kb("VmHWM"));
    return 0;
}
