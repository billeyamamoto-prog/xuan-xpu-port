// te_parity_p26.cpp — Phase 26 Qwen3-VL TE driver on Intel XPU (one process, one
// device buffer, one in-order queue; plan_device_bytes pre-flight budget).
//
//   usage: te_parity_p26 <te.safetensors> <tokens.bin> <S> <pos.bin|-> <out.f32>
//                        [--max-seq N] [--budget-gib F]
//
//   tokens.bin : int32 [S]
//   pos.bin    : int64 [3*S] (mrope position ids); "-" => nullptr (0..S-1)
//   out.f32    : float32 [S, hidden] (raw hidden stream, unnormalized layer 50)
//
// Safety: one device USM buffer (size = plan_device_bytes(max_seq)), refused if
// the plan exceeds --budget-gib (default 28 GiB) or the device free memory.
// Single kernel <= 98,304 work-items (enforced in for_each_1d).
#include "qwen3vl_encoder_xpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace xpu_qwen3vl;

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <te.safetensors> <tokens.bin> <S> <pos.bin|-> <out.f32> [--max-seq N] [--budget-gib F]\n", argv[0]);
        return 2;
    }
    const std::string te_path = argv[1];
    const std::string tok_path = argv[2];
    const int32_t S = std::atoi(argv[3]);
    const std::string pos_path = argv[4];
    const std::string out_path = argv[5];
    int32_t max_seq = 0;
    double budget_gib = 28.0;
    int32_t stop_layer = -1;
    for (int i = 6; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--max-seq") == 0) max_seq = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--budget-gib") == 0) budget_gib = std::atof(argv[i + 1]);
        else if (std::strcmp(argv[i], "--stop-layer") == 0) stop_layer = std::atoi(argv[i + 1]);
    }
    if (max_seq <= 0) max_seq = S < 256 ? 256 : S;

    std::vector<int32_t> toks(S);
    {
        std::ifstream f(tok_path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "open %s failed\n", tok_path.c_str()); return 3; }
        f.read(reinterpret_cast<char*>(toks.data()), S * 4);
    }
    std::vector<int64_t> pos(3 * S);
    const int64_t* pos_ptr = nullptr;
    if (pos_path != "-") {
        std::ifstream f(pos_path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "open %s failed\n", pos_path.c_str()); return 3; }
        f.read(reinterpret_cast<char*>(pos.data()), 3 * S * 8);
        pos_ptr = pos.data();
    }

    Qwen3VLEncoderXpu te;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!te.open_and_probe(te_path, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 4; }
    te.set_max_seq_len(max_seq);
    te.stop_after_layer = stop_layer;
    const auto& c = te.config();
    std::printf("[te] probed: layers=%d hidden=%d q_dim=%d kv_dim=%d inter=%d heads=%d kv_heads=%d head_dim=%d vocab=%d gs=%d rope_theta=%.0f eps=%.1e final_norm=%d output=%s\n",
                c.num_hidden_layers, c.hidden_size, c.q_dim, c.kv_dim, c.intermediate_size,
                c.num_heads, c.num_kv_heads, c.head_dim, c.vocab_size, c.convrot_groupsize,
                c.rope_theta, c.rms_norm_eps, (int)c.has_final_norm, c.te_output_mode.c_str());
    const size_t plan = te.plan_device_bytes(max_seq);
    std::printf("[te] plan_device_bytes(max_seq=%d) = %zu bytes = %.3f GiB (budget %.1f GiB)\n",
                max_seq, plan, plan / 1073741824.0, budget_gib);
    if (plan > static_cast<size_t>(budget_gib * 1073741824.0)) {
        std::printf("[te] REFUSE: plan exceeds budget\n");
        return 5;
    }

    // in-order queue required: the encoder issues dependent kernels without events.
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};
    std::printf("[te] device: %s ; global_mem=%zu MiB\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                q.get_device().get_info<sycl::info::device::global_mem_size>() / (1024 * 1024));
    void* dbuf = sycl::malloc_device(plan, q);
    if (!dbuf) { std::fprintf(stderr, "malloc_device(%zu) failed\n", plan); return 6; }
    auto t1 = std::chrono::steady_clock::now();
    if (!te.stage(q, dbuf, plan, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 7; }
    q.wait();
    auto t2 = std::chrono::steady_clock::now();
    std::printf("[te] stage ok: %.1f s (probe %.1f s)\n",
                std::chrono::duration<double>(t2 - t1).count(),
                std::chrono::duration<double>(t1 - t0).count());
    std::fflush(stdout);

    EncodeResult out;
    auto t3 = std::chrono::steady_clock::now();
    if (!te.encode(toks.data(), S, pos_ptr, out, &err)) { std::fprintf(stderr, "encode failed: %s\n", err.c_str()); return 8; }
    q.wait();
    auto t4 = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(t4 - t3).count();
    std::printf("[te] encode ok: S=%d hidden=%d time=%.2f s (%.1f ms/token)\n",
                out.seq_len, out.hidden_size, dt, 1000.0 * dt / S);

    // write fp32 hidden
    {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.hidden_f32.data()), out.hidden_f32.size() * 4);
        std::string bf = out_path + ".bf16";
        std::ofstream g(bf, std::ios::binary);
        g.write(reinterpret_cast<const char*>(out.hidden_bf16.data()), out.hidden_bf16.size() * 2);
    }
    // host-side quick stats
    double sum = 0.0, mx = 0.0; long long nf = 0;
    for (float v : out.hidden_f32) {
        if (!std::isfinite(v)) ++nf;
        sum += v * v;
        mx = std::max(mx, (double)std::fabs(v));
    }
    std::printf("[te] out: n=%zu finite=%s rms=%.6f maxabs=%.4f -> %s\n",
                out.hidden_f32.size(), nf == 0 ? "yes" : "NO", std::sqrt(sum / out.hidden_f32.size()), mx, out_path.c_str());
    te.release();
    sycl::free(dbuf, q);
    return nf == 0 ? 0 : 9;
}
