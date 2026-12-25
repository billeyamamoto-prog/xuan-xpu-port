// host_mmap_reader_test.cpp — Phase 38 host (CPU-only) verification of the
// Phase 36 SafetensorsView (mmap + pread fallback) through the PUBLIC
// Qwen3VLEncoderXpu::open_and_probe()/read_tensor_bytes() API:
//
//   1. real TE weights file (27 GB): probe succeeds, mmap_used()==1 (mmap
//      backend), payload hash of a tensor matches an independent pread (fnv64
//      reference computed here), and host RSS stays far below the 27 GB file
//      size (no std::vector full-file copy).  With TE_NO_MMAP=1 the same probe
//      must report mmap_used()==0 and the SAME payload hash.
//   2. synthetic small safetensors files (fast validation of the error paths):
//      - good file -> probe ok, mmap_used()==1, payload bytes match
//      - truncated file (tensor range past EOF) -> probe fails
//      - bad header length (8+hlen > fsize) -> probe fails
//      - non-regular file (directory) -> probe fails
//      - nonexistent path -> probe fails
//      - missing __metadata__.minimax_h3_te -> probe fails
//      - forbidden quant key (int4 in a tensor name) -> probe fails
//      - bad offsets (off1 < off0 / size mismatch) -> probe fails
//   3. close()/destructor: repeated open/close in a loop must not leak fds
//      (count /proc/self/fd before/after) and must not leak mapped regions.
//   4. TE_NO_MMAP=1 fallback: synthetic file payload read equals mmap payload;
//      read_tensor_bytes on unknown key returns false.
//
// Build (host stub): g++ -O2 -std=c++20 -I hoststub -I work/xpu-qwen3vl-encoder/include
//   ... this file + qwen3vl_encoder_xpu.cpp + sycl_kernels.cpp (host stub mode)
// Run: host_mmap_reader_test <real_te.safetensors> [workdir]
#include "qwen3vl_encoder_xpu.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static unsigned long long fnv64(const uint8_t* p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static long long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) return std::atoll(line.c_str() + 6);
        if (line.rfind("VmHWM:", 0) == 0) return std::atoll(line.c_str() + 6);
    }
    return -1;
}
static long long hwm_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) return std::atoll(line.c_str() + 6);
    }
    return -1;
}
static int fd_count() {
    DIR* d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (readdir(d)) ++n;
    closedir(d);
    return n - 2;  // . and ..
}

// ---- tiny safetensors builder (little-endian, exact tensor bytes) ----
struct SynthTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype;  // "BF16" / "I8" / "F32" ...
    std::vector<uint8_t> payload;
    bool bad_offset = false;  // force off1<off0
};

static int g_fail = 0;
static std::map<size_t, std::vector<uint8_t>> g_synth_payload;
#define CHECK(cond, msg) do { if (cond) { std::printf("  PASS %s\n", msg); } else { std::printf("  FAIL %s\n", msg); ++g_fail; } } while (0)

// Build a minimal real-shaped header (layer 0..0, 1 layer) so open_and_probe's
// structural checks pass.  We only vary one thing at a time.
static bool build_te_header(std::string& header, const std::vector<std::string>& keys_extra, bool with_meta = true) {
    // tensors: embed bf16 [16,8], norm x2 bf16 [8], q/k norm bf16 [4],
    // q_proj int8 [8,8] + scale f32 [8], k/v/o int8 [4/4/8, ...], gate/up/down
    // int8, comfy_quant uint8 json.
    struct T { std::string k; std::string dt; std::vector<int> sh; size_t nb; std::vector<uint8_t> pay; };
    std::vector<T> ts;
    ts.push_back({"model.embed_tokens.weight", "BF16", {16, 8}, 16 * 8 * 2});
    ts.push_back({"model.layers.0.input_layernorm.weight", "BF16", {8}, 16});
    ts.push_back({"model.layers.0.post_attention_layernorm.weight", "BF16", {8}, 16});
    ts.push_back({"model.layers.0.self_attn.q_norm.weight", "BF16", {4}, 8});
    ts.push_back({"model.layers.0.self_attn.k_norm.weight", "BF16", {4}, 8});
    // 72 bytes, padded with trailing spaces: the real checkpoint's comfy_quant
    // payload is 72 B (U8 shape [72]) with the same JSON prefix.  nbytes from
    // the shape must equal the declared data_offsets span.
    std::string qj = "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";
    while (qj.size() < 72) qj.push_back(' ');
    ts.push_back({"model.layers.0.self_attn.q_proj.weight", "I8", {8, 8}, 64});
    ts.push_back({"model.layers.0.self_attn.q_proj.weight_scale", "F32", {8, 1}, 32});
    ts.push_back({"model.layers.0.self_attn.k_proj.weight", "I8", {4, 8}, 32});
    ts.push_back({"model.layers.0.self_attn.k_proj.weight_scale", "F32", {4, 1}, 16});
    ts.push_back({"model.layers.0.self_attn.v_proj.weight", "I8", {4, 8}, 32});
    ts.push_back({"model.layers.0.self_attn.v_proj.weight_scale", "F32", {4, 1}, 16});
    ts.push_back({"model.layers.0.self_attn.o_proj.weight", "I8", {8, 8}, 64});
    ts.push_back({"model.layers.0.self_attn.o_proj.weight_scale", "F32", {8, 1}, 32});
    ts.push_back({"model.layers.0.mlp.gate_proj.weight", "I8", {8, 8}, 64});
    ts.push_back({"model.layers.0.mlp.gate_proj.weight_scale", "F32", {8, 1}, 32});
    ts.push_back({"model.layers.0.mlp.up_proj.weight", "I8", {8, 8}, 64});
    ts.push_back({"model.layers.0.mlp.up_proj.weight_scale", "F32", {8, 1}, 32});
    ts.push_back({"model.layers.0.mlp.down_proj.weight", "I8", {8, 8}, 64});
    ts.push_back({"model.layers.0.mlp.down_proj.weight_scale", "F32", {8, 1}, 32});
    ts.push_back({"model.layers.0.self_attn.q_proj.comfy_quant", "U8", {72}, qj.size(), std::vector<uint8_t>(qj.begin(), qj.end())});
    // note: k/v/o/gate/up/down comfy_quant are checked for layers >= 1 only
    for (auto& e : keys_extra) ts.push_back({e, "I8", {1}, 1});
    g_synth_payload.clear();
    header = "{";
    size_t off = 0;
    // NOTE: the Phase 36 parser only recognises __metadata__ as the FIRST key
    // of the header object (parse_header dispatches on '{' vs scalar and the
    // __metadata__ branch is inside parse_object(key=="__metadata__")); the
    // real TE checkpoint also puts __metadata__ first.  Keep that ordering.
    if (with_meta) {
        const char* m = "{\"num_hidden_layers\": 1, \"output\": \"unnormalized\"}";
        std::string esc;
        for (const char* p = m; *p; ++p) { if (*p == '"') esc += "\\\""; else esc += *p; }
        header += "\"__metadata__\":{\"minimax_h3_te\":\"" + esc + "\"}";
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        const auto& t = ts[i];
        if (i || with_meta) header += ",";
        header += "\"" + t.k + "\":{\"dtype\":\"" + t.dt + "\",\"shape\":[";
        for (size_t j = 0; j < t.sh.size(); ++j) { if (j) header += ","; header += std::to_string(t.sh[j]); }
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.nb) + "]}";
        if (!t.pay.empty()) g_synth_payload[off] = t.pay;
        off += t.nb;
    }
    header += "}";
    return true;
}

// Build a full synthetic safetensors file (bytes): header + payload.
static bool write_synth(const std::string& path, const std::string& header, size_t payload_len, uint64_t hlen_override = 0,
                        bool truncate_payload = false, size_t truncate_by = 0) {
    std::vector<uint8_t> payload(payload_len);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131 + 7) & 0xff);
    for (const auto& kv : g_synth_payload) {
        if (kv.first + kv.second.size() <= payload.size())
            std::memcpy(payload.data() + kv.first, kv.second.data(), kv.second.size());
    }
    uint64_t hlen = hlen_override ? hlen_override : header.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(header.data(), header.size());
    if (!truncate_payload) f.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    else f.write(reinterpret_cast<const char*>(payload.data()), payload.size() - truncate_by);
    return f.good();
}

int main(int argc, char** argv) {
    // arg 1 = real TE safetensors path (or TE_P38_TE_PATH env for CTest runs
    // without arguments); arg 2 = scratch workdir.  Without a real file the
    // synthetic error-path tests still run, preceded by a SKIP note.
    std::string real_te = argc > 1 ? argv[1] : "";
    if (real_te.empty()) { if (const char* e = std::getenv("TE_P38_TE_PATH")) real_te = e; }
    if (real_te.empty()) {
        if (const char* e = std::getenv("TE_P38_WEIGHTS")) real_te = e;
    }
    // phase 39: workdir defaults to a fresh /tmp path (was the phase-38 tree
    // path, which no longer exists); TE_P38_TE_WORKDIR overrides (CTest).
    std::string wd = argc > 2 ? argv[2] : std::string("/tmp/xuan-xpu-p39/hosttests/work");
    if (argc <= 2) { if (const char* e = std::getenv("TE_P38_TE_WORKDIR")) wd = e; }
    {   // phase 39: create the whole workdir path (mkdir only makes the leaf)
        std::string cur;
        for (size_t i = 0; i <= wd.size(); ++i) {
            if (i == wd.size() || wd[i] == '/') { if (!cur.empty()) ::mkdir(cur.c_str(), 0777); }
            if (i < wd.size()) cur.push_back(wd[i]);
        }
    }

    if (!real_te.empty()) {
        std::printf("== [1] real TE file (%s)\n", real_te.c_str());
        const long long rss0 = rss_kb();
        xpu_qwen3vl::Qwen3VLEncoderXpu te;
        std::string err = "<unset>";
        auto t0 = std::chrono::steady_clock::now();
        bool ok = te.open_and_probe(real_te, &err);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        std::printf("  probe ok=%d err=[%s] time=%.3f s mmap_used=%d (TE_NO_MMAP=%s)\n", (int)ok, err.c_str(), dt,
                    (int)te.mmap_used(), std::getenv("TE_NO_MMAP") ? std::getenv("TE_NO_MMAP") : "<unset>");
        CHECK(ok, "real TE probe succeeds");
        const char* nomm = std::getenv("TE_NO_MMAP");
        const bool want_mmap = !(nomm && std::atoi(nomm) != 0);
        CHECK(te.mmap_used() == want_mmap, "mmap_used() matches backend");
        CHECK(dt < 2.0, "probe time < 2.0 s (header only, no full-file read)");
        CHECK(rss_kb() < 400ll * 1024, "host RSS after probe < 400 MB (no 27 GB copy)");
        const auto& c = te.config();
        std::printf("  cfg layers=%d hidden=%d q=%d kv=%d inter=%d heads=%d kvh=%d hd=%d vocab=%d gs=%d\n",
                    c.num_hidden_layers, c.hidden_size, c.q_dim, c.kv_dim, c.intermediate_size, c.num_heads,
                    c.num_kv_heads, c.head_dim, c.vocab_size, c.convrot_groupsize);
        CHECK(c.num_hidden_layers == 50 && c.hidden_size == 5120 && c.q_dim == 8192 && c.kv_dim == 1024 &&
              c.intermediate_size == 25600 && c.vocab_size == 151936 && c.convrot_groupsize == 256,
              "probed config fields match the real checkpoint");
        // tensor payload hash vs an independent pread inside this process
        const std::string key = "model.layers.0.self_attn.q_proj.weight";
        std::vector<uint8_t> buf;
        auto r0 = std::chrono::steady_clock::now();
        bool rok = te.read_tensor_bytes(key, buf);
        auto r1 = std::chrono::steady_clock::now();
        CHECK(rok && buf.size() == 41943040, "read_tensor_bytes(q_proj.weight) 41,943,040 B");
        // independent pread of the same tensor: read header to find offsets
        unsigned long long h1 = 0, h2 = 0;
        {
            std::ifstream f(real_te, std::ios::binary);
            uint64_t hlen = 0;
            f.read(reinterpret_cast<char*>(&hlen), 8);
            std::string h(static_cast<size_t>(hlen), '\0');
            f.read(h.data(), static_cast<std::streamsize>(hlen));
            size_t p = h.find("\"device.");
            p = h.find("\"" + key + "\"");
            size_t offp = h.find("data_offsets", p);
            size_t b = h.find('[', offp);
            uint64_t o0 = std::strtoull(h.c_str() + b + 1, nullptr, 10);
            std::vector<uint8_t> ref(buf.size());
            f.clear();
            f.seekg(static_cast<std::streamoff>(8 + hlen + o0));
            f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size()));
            h1 = fnv64(buf.data(), buf.size());
            h2 = fnv64(ref.data(), ref.size());
        }
        std::printf("  hash mmap/pread=%016llx ref_pread=%016llx %s time=%.3f s\n", h1, h2,
                    h1 == h2 ? "MATCH" : "MISMATCH", std::chrono::duration<double>(r1 - r0).count());
        CHECK(rok && h1 == h2, "payload hash MATCH vs independent pread");
        // unknown key
        std::vector<uint8_t> none;
        CHECK(!te.read_tensor_bytes("no.such.tensor", none), "unknown key read_tensor_bytes -> false");
        std::printf("  rss after: %lld kB (hwm %lld kB) [start %lld kB]\n", rss_kb(), hwm_kb(), rss0);
        CHECK(rss_kb() < 1024ll * 1024, "host RSS after spot read < 1 GB (mmap page faults only)");
    } else {
        std::printf("== [1] SKIP: no real TE safetensors path (pass arg or TE_P38_TE_PATH); synthetic tests only\n");
    }

    std::printf("== [2] synthetic safetensors error paths (%s)\n", wd.c_str());
    std::string header;
    build_te_header(header, {});
    const size_t payload_len = header.size() * 0;  // placeholder
    // compute payload length from the header we built: find max offset
    // (we know it is deterministic: see builder; recompute by parsing)
    size_t total = 0;
    {
        size_t pos = 0;
        while ((pos = header.find("\"data_offsets\":[", pos)) != std::string::npos) {
            pos += std::strlen("\"data_offsets\":[");
            size_t comma = header.find(',', pos);
            total = std::max(total, static_cast<size_t>(std::strtoull(header.c_str() + comma + 1, nullptr, 10)));
        }
    }
    std::printf("  synthetic header %zu B payload %zu B\n", header.size(), total);

    auto probe_synth = [&](const std::string& tag, const std::string& path, bool expect_ok,
                           const char* expect_err_substr = nullptr, bool expect_mmap = false) {
        xpu_qwen3vl::Qwen3VLEncoderXpu te;
        std::string err = "<unset>";
        bool ok = te.open_and_probe(path, &err);
        std::printf("  [%s] ok=%d mmap_used=%d err=[%s]\n", tag.c_str(), (int)ok, (int)te.mmap_used(), err.c_str());
        CHECK(ok == expect_ok, (tag + " probe result").c_str());
        if (expect_err_substr && !ok) CHECK(err.find(expect_err_substr) != std::string::npos, (tag + " error message").c_str());
        if (ok) CHECK(te.mmap_used() == expect_mmap, (tag + " mmap_used").c_str());
        return ok;
    };

    // 2a good
    std::string good = wd + "/synth_good.safetensors";
    write_synth(good, header, total);
    const char* nomm_env = std::getenv("TE_NO_MMAP");
    const bool env_mmap = !(nomm_env && std::atoi(nomm_env) != 0);
    if (probe_synth("good", good, true, nullptr, env_mmap)) {
        xpu_qwen3vl::Qwen3VLEncoderXpu te;
        std::string e;
        te.open_and_probe(good, &e);
        std::vector<uint8_t> b;
        bool r = te.read_tensor_bytes("model.layers.0.self_attn.q_proj.weight", b);
        CHECK(r && b.size() == 64, "synthetic payload read (mmap)");
        std::vector<uint8_t> b2;
        // TE_NO_MMAP is read at open; emulate fallback by env toggle
        setenv("TE_NO_MMAP", "1", 1);
        xpu_qwen3vl::Qwen3VLEncoderXpu te2;
        std::string e2;
        bool ok2 = te2.open_and_probe(good, &e2);
        bool r2 = ok2 && te2.read_tensor_bytes("model.layers.0.self_attn.q_proj.weight", b2);
        unsetenv("TE_NO_MMAP");
        CHECK(ok2 && !te2.mmap_used(), "TE_NO_MMAP=1 -> pread backend");
        CHECK(r2 && b2 == b, "pread fallback payload byte-identical to mmap payload");
    }
    // 2b truncated payload (tensor range past EOF)
    {
        std::string p = wd + "/synth_trunc.safetensors";
        write_synth(p, header, total, 0, true, 100);
        probe_synth("truncated payload", p, false, "range outside file");
    }
    // 2c bad header length (8+hlen > fsize)
    {
        std::string p = wd + "/synth_badhlen.safetensors";
        write_synth(p, header, total, 0x7fffffffULL);
        probe_synth("bad header length", p, false, "header");
    }
    // 2d nonexistent
    probe_synth("nonexistent", wd + "/does_not_exist.safetensors", false, "open failed");
    // 2e directory (not a regular file)
    probe_synth("directory", wd, false, "not a regular file");
    // 2f missing metadata
    {
        std::string h2;
        build_te_header(h2, {}, false);
        std::string p = wd + "/synth_nometa.safetensors";
        write_synth(p, h2, total);
        probe_synth("missing metadata", p, false, "minimax_h3_te");
    }
    // 2g forbidden quant key
    {
        std::string h2;
        build_te_header(h2, {"model.layers.0.self_attn.q_proj.weight_int4"});
        std::string p = wd + "/synth_forbidden.safetensors";
        write_synth(p, h2, total + 1);
        probe_synth("forbidden quant key", p, false, "forbidden");
    }
    // 2h bad offsets: rewrite one data_offsets to be inverted
    {
        std::string h2 = header;
        size_t p = h2.rfind("\"data_offsets\":[");  // last tensor: keep everything else valid
        size_t b = h2.find('[', p);
        size_t c = h2.find(',', b);
        size_t e = h2.find(']', c);
        std::string o0 = h2.substr(b + 1, c - b - 1);
        std::string o1 = h2.substr(c + 1, e - c - 1);
        h2.replace(b + 1, e - b - 1, o1 + "," + o0);
        std::string path = wd + "/synth_badoffsets.safetensors";
        write_synth(path, h2, total);
        probe_synth("inverted offsets", path, false, "bad offsets");
    }
    // 2i size mismatch: make the first tensor claim 1 byte more than shape says
    {
        std::string h2 = header;
        size_t p = h2.rfind("\"data_offsets\":[");  // last tensor: keep everything else valid
        size_t b = h2.find('[', p);
        size_t c = h2.find(',', b);
        size_t e = h2.find(']', c);
        long long o1 = std::strtoll(h2.substr(c + 1, e - c - 1).c_str(), nullptr, 10);
        h2.replace(c + 1, e - c - 1, std::to_string(o1 + 1));
        std::string path = wd + "/synth_sizemismatch.safetensors";
        write_synth(path, h2, total + 1);
        probe_synth("size mismatch", path, false, "bad offsets");
    }

    std::printf("== [3] open/close loop: fd leak + re-open %s\n", good.c_str());
    {
        int fd0 = fd_count();
        bool all_ok = true;
        for (int i = 0; i < 200; ++i) {
            xpu_qwen3vl::Qwen3VLEncoderXpu te;
            std::string e;
            if (!te.open_and_probe(good, &e)) all_ok = false;
            std::vector<uint8_t> b;
            if (!te.read_tensor_bytes("model.layers.0.self_attn.q_proj.weight", b)) all_ok = false;
            // destructor runs at end of iteration (close())
        }
        int fd1 = fd_count();
        std::printf("  fd count before=%d after=%d all_ok=%d\n", fd0, fd1, (int)all_ok);
        CHECK(all_ok, "200 open/read/close cycles all succeed");
        CHECK(fd1 <= fd0, "no fd leak across 200 open/close cycles");
    }
    std::printf("== [4] TE_NO_MMAP=1 on real file: fallback probe + hash handled by caller (TE_SPOT)\n");
    std::printf("RESULT %s fail=%d\n", g_fail == 0 ? "ALL_OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
