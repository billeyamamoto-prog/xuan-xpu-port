// dit_p6_sycl_runtime.cpp — phase 45 (item 129): real P6DiTRuntime over the
// validated p6/p13b DiT library (xpu/phase6/p6_dit.cpp + xpu/phase13/p13b_dit.cpp).
//
// BUILD (B70, CPU-only compile allowed; DO NOT run on the GPU in phase 45):
//   source /opt/intel/oneapi/setvars.sh
//   cd /tmp/xuan-xpu-p45/snap
//   # 1) build libp6dit.so exactly like phase 8/13 (p6_build.py copies the
//   #    phase-5 driver sources; libp6dit.so exposes the extern "C" p6_* API
//   #    and, when p13b_dit.cpp is linked too, the p13b_* fp API).
//   icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp \
//        -o build/libp6dit.so -I /opt/intel/oneapi/dnnl/2026.1/include \
//        -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -ldl
//   # 2) build this runtime TU + link it together with libp6dit (or the
//   #    p6_dit.cpp/p13b_dit.cpp sources directly) into the pipeline.
//   icpx -fsycl -O3 -std=c++20 -fPIC -I xpu-pipeline/include \
//        -c sycl_src/dit_p6_sycl_runtime.cpp -o build/dit_p6_sycl_runtime.o
//   # 3) link the pipeline test/binary with build/dit_p6_sycl_runtime.o
//   #    -lp6dit -ldnnl (or the p6/p13b sources).
//
// The runtime is the ONLY file in phase 45 that touches the p6/p13b ABI; the
// mapping logic (patchify / pack / segment mod rows) lives in dit_adapter.cpp
// and is unit-tested on the host with a fake runtime.  This TU is a thin
// vtable: p6dit_runtime() returns a static P6DiTRuntime whose function
// pointers call p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/
// p6_forward (or p13b_open/p13b_forward_fp when compiled with
// -DP6DIT_USE_P13B_FP=1) with the opaque handle as `user`.
//
// Hosts: the p6 extern "C" API is declared here (not via p6_dit.cpp's
// internal P6Ctx type); the runtime never includes the DiT implementation, so
// the DiT math/parameters stay untouched in the validated phase-6/13 files.
//
// SPDX-License-Identifier: Apache-2.0

#include "dit_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---- validated p6 / p13b extern "C" API (xpu/phase6/p6_dit.cpp,
//      xpu/phase13/p13b_dit.cpp) -------------------------------------------
extern "C" {
const char* p6_last_error();
int p6_open(const char* ckpt, int nlayers, int with_top);
void p6_close(int h);
int p6_reset(int h, int S, int M);
int p6_upload(int h, const void* x_bf16, const int32_t* seg, int nseg, int M,
              const float* tvals, const float* cosf, const float* sinf);
int p6_embed_batch(int h, int kind, const void* rows, int n_rows,
                   void* out_bf16, double* ms);
int p6_text_rope(int h, int n_text, const float* cosf, const float* sinf);
int p6_forward(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows,
               int na, void* out_video_f32, void* out_audio_f32, double* ms);
// phase 47 (additive): release the p6 device weight tensors (the validated
// p6_close only frees top-level scratch; the staged pipeline frees the DiT
// weights at the DiT stage boundary).
void p6_release_weights(int h);
#ifdef P6DIT_USE_P13B_FP
int p13b_open(const char* ckpt, int nlayers, int with_top);
void p13b_close(int h);
int p13b_forward_fp(int h, const int32_t* vid_rows, int nv,
                    const int32_t* aud_rows, int na, void* out_video_f32,
                    void* out_audio_f32, double* ms);
#endif
}

namespace {

struct RtState {
    int h = -1;
    bool fp = false;
    float inv_freq[16] = {0};
    bool have_inv_freq = false;
    size_t weights_bytes = 0;   // phase 47: safetensors payload bytes (plan)
};

RtState g_state;

// phase 47 (item 134): plan measurement helper.  Read the safetensors header
// only (no mmap of the 21 GB file) and sum the tensor payload bytes that the
// p6 loader actually allocates on the device: the 50 block weights + top
// layer + cond weights + adaln_t_table.  We use a conservative HEADER SUM of
// all tensor payloads (the checkpoint is a DiT-only pruned int8 file: its
// tensors are the ones p6 loads plus the always-resident rope.inv_freq and
// small metadata; the delta vs the exact p6 loader list is < 1 MiB).  The
// measured peak (20,943 MiB at S=11) is compared with this number in the
// report.
static size_t read_weights_bytes(const char* path) {
    if (!path) return 0;
    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;
    unsigned char hb[8];
    if (std::fread(hb, 1, 8, f) != 8) { std::fclose(f); return 0; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | hb[i];
    if (hlen < 2 || hlen > (64ull << 20)) { std::fclose(f); return 0; }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    if (std::fread(hdr.data(), 1, hdr.size(), f) != hdr.size()) { std::fclose(f); return 0; }
    std::fclose(f);
    // Sum every "data_offsets":[a,b] payload in the header.  The header is a
    // JSON object mapping tensor name -> {"dtype":..,"shape":[..],"data_offsets":[a,b]}.
    size_t total = 0;
    const std::string key = "\"data_offsets\"";
    size_t pos = 0;
    while ((pos = hdr.find(key, pos)) != std::string::npos) {
        size_t ob = hdr.find('[', pos);
        if (ob == std::string::npos) break;
        const char* p = hdr.c_str() + ob + 1;
        char* e = nullptr;
        const long long a = std::strtoll(p, &e, 10);
        if (e == p) { pos = ob + 1; continue; }
        p = e;
        while (*p == ',' || *p == ' ') ++p;
        const long long b = std::strtoll(p, &e, 10);
        if (e == p || b < a) { pos = ob + 1; continue; }
        total += static_cast<size_t>(b - a);
        pos = e - hdr.c_str();
    }
    return total;
}

// phase 47: p13b fp scratch (p13b_open allocates wscratch [28672,5376] bf16 +
// hmat [256,256] f32) + the p6 activation workspace sizing formula:
//   x [S,5376] bf16, qkv [S,21504] bf16, attn [S,7168] bf16, fc1 [S,14336] bf16,
//   delta [S,5376] bf16, qi8 [S,21504] int8, qscale [S] f32, mod_row/final_mod_row
//   [S] i32, mod6 6*3*5376 bf16, raw_adaln 3*5376 f32, te [M*3,5376] f32,
//   cosf/sinf [S,48] f32, tvals [M] f32
// plus the embed scratch (text n*5120 bf16 + n*5376 bf16 -> ~0.1 GiB max for
// n=3; cond rows small).  This mirrors p6 alloc_ws() + p13b scratch.
static constexpr size_t kP13bWscratchBytes = 28672ull * 5376ull * 2ull;
static constexpr size_t kP13bHmatBytes = 256ull * 256ull * 4ull;
static size_t p6_workspace_bytes(int32_t S, int32_t M) {
    if (S <= 0) S = 1;
    if (M <= 0) M = 2;
    const size_t s = static_cast<size_t>(S);
    const size_t m = static_cast<size_t>(M);
    size_t b = 0;
    // p5_dit_run.cpp alloc_ws(): HIDDEN=5376, INNER=7168, FFN=14336,
    // ADALN_N=96768 (= 6*3*HIDDEN), qkv 3*INNER=21504.
    b += s * 5376ull * 2ull;      // x bf16
    b += s * 21504ull * 2ull;     // qkv bf16 (3*INNER)
    b += s * 7168ull * 2ull;      // attn bf16 (INNER)
    b += s * 28672ull * 2ull;     // fc1 bf16 (2*FFN)
    b += s * 5376ull * 2ull;      // delta bf16
    b += s * 21504ull * 1ull;     // qi8 int8
    b += s * 4ull;                // qscale f32
    b += s * 4ull;                // mod_row i32
    b += s * 4ull;                // final_mod_row i32
    b += 6ull * m * 3ull * 5376ull * 2ull;  // mod6 bf16 [6][M*3][HIDDEN]
    b += m * 3ull * 96768ull * 4ull;        // raw_adaln f32 [M][3][ADALN_N]
    b += m * 8ull * 4ull;                   // te f32 [M][8]
    b += s * 48ull * 4ull * 2ull; // cosf/sinf f32 [S,48]
    b += m * 4ull;                // tvals f32
    return b;
}

static size_t rt_plan_device_bytes(void*, const char* ckpt, int32_t S,
                                   int32_t M) {
    size_t total = 0;
    // weights bytes: from the header scan of the checkpoint (cached after
    // open; a fresh scan when called at probe time before open).
    if (ckpt && g_state.weights_bytes == 0) g_state.weights_bytes = read_weights_bytes(ckpt);
    if (g_state.weights_bytes > 0) total = g_state.weights_bytes;
    total += kP13bWscratchBytes + kP13bHmatBytes;
    total += p6_workspace_bytes(S, M);
    // small fixed cond/label margin (cond embed scratch M=4 rows, label tables)
    total += 8ull * 1024ull * 1024ull;
    return total;
}


// Minimal safetensors header scan for rope.inv_freq (f32 [16]): the file is
// 8-byte little-endian header length + JSON header (names, dtype, shape,
// data_offsets).  We only need this one tensor; read it with pread and do not
// map the 21 GB file.  Original code (same scanner approach as
// xpu/src/p5_safetensors.hpp) — no third-party code.
static bool read_rope_inv_freq(const char* path, float* out16) {
    if (!path || !out16) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    unsigned char hb[8];
    if (std::fread(hb, 1, 8, f) != 8) { std::fclose(f); return false; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | hb[i];
    if (hlen < 2 || hlen > (64ull << 20)) { std::fclose(f); return false; }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    if (std::fread(hdr.data(), 1, hdr.size(), f) != hdr.size()) { std::fclose(f); return false; }
    // find "rope.inv_freq" then its data_offsets pair
    const std::string key = "\"rope.inv_freq\"";
    size_t k = hdr.find(key);
    if (k == std::string::npos) { std::fclose(f); return false; }
    size_t ob = hdr.find("data_offsets", k);
    if (ob == std::string::npos) { std::fclose(f); return false; }
    ob = hdr.find('[', ob);
    if (ob == std::string::npos) { std::fclose(f); return false; }
    const char* p = hdr.c_str() + ob + 1;
    char* e = nullptr;
    const long long a = std::strtoll(p, &e, 10);
    if (e == p) { std::fclose(f); return false; }
    p = e;
    while (*p == ',' || *p == ' ') ++p;
    const long long b = std::strtoll(p, &e, 10);
    if (e == p || b - a != 16 * 4) { std::fclose(f); return false; }
    // data section starts after 8 + hlen; data_offsets are relative to it
    const long long data_start = 8 + static_cast<long long>(hlen);
    float buf[16];
    if (std::fseek(f, data_start + a, SEEK_SET) != 0) { std::fclose(f); return false; }
    if (std::fread(buf, 1, sizeof(buf), f) != sizeof(buf)) { std::fclose(f); return false; }
    std::fclose(f);
    for (int i = 0; i < 16; ++i) out16[i] = buf[i];
    return true;
}

int rt_open(void** user_io, const char* ckpt, int nlayers, int with_top,
            std::string* err) {
    (void)user_io;
#ifdef P6DIT_USE_P13B_FP
    int h = p13b_open(ckpt, nlayers, with_top);
    if (h < 0) {
        if (err) *err = std::string("p13b_open failed: ") +
#ifdef P6DIT_USE_P13B_FP
                        p6_last_error()
#else
                        p6_last_error()
#endif
            ;
        return -1;
    }
    g_state.h = h;
    g_state.fp = true;
#else
    int h = p6_open(ckpt, nlayers, with_top);
    if (h < 0) {
        if (err) *err = std::string("p6_open failed: ") + p6_last_error();
        return -1;
    }
    g_state.h = h;
    g_state.fp = false;
#endif
    g_state.have_inv_freq = read_rope_inv_freq(ckpt, g_state.inv_freq);
    g_state.weights_bytes = read_weights_bytes(ckpt);
    if (user_io) *user_io = &g_state;
    return 0;
}
bool rt_rope_inv_freq(void* user, float* inv_freq16) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || !inv_freq16 || !s->have_inv_freq) return false;
    std::memcpy(inv_freq16, s->inv_freq, sizeof(s->inv_freq));
    return true;
}
int rt_close(void* user) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return 0;
#ifdef P6DIT_USE_P13B_FP
    if (s->fp) {
        // phase 47: p13b scratch -> p6 weights -> p6 top-level scratch: the
        // staged pipeline needs the ~19.5 GiB DiT weights released at the DiT
        // stage boundary (p6_release_weights is the additive release added
        // for phase 47; p6_close remains the validated top-level free).
        p13b_close(s->h);
        p6_release_weights(s->h);
        p6_close(s->h);
        s->h = -1;
        return 0;
    }
#endif
    p6_release_weights(s->h);
    p6_close(s->h);
    s->h = -1;
    return 0;
}
int rt_reset(void* user, int S, int M) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return -1;
    return p6_reset(s->h, S, M);
}
int rt_upload(void* user, const void* x_bf16, const int32_t* seg, int nseg,
              int M, const float* tvals, const float* cosf,
              const float* sinf) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return -1;
    return p6_upload(s->h, x_bf16, seg, nseg, M, tvals, cosf, sinf);
}
int rt_embed_batch(void* user, int kind, const void* rows, int n_rows,
                   void* out_bf16, double* ms) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return -1;
    return p6_embed_batch(s->h, kind, rows, n_rows, out_bf16, ms);
}
int rt_text_rope(void* user, int n_text, const float* cosf, const float* sinf) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return -1;
    return p6_text_rope(s->h, n_text, cosf, sinf);
}
int rt_forward(void* user, const int32_t* vr, int nv, const int32_t* ar,
               int na, void* ov, void* oa, double* ms) {
    RtState* s = static_cast<RtState*>(user);
    if (!s || s->h < 0) return -1;
#ifdef P6DIT_USE_P13B_FP
    if (s->fp) return p13b_forward_fp(s->h, vr, nv, ar, na, ov, oa, ms);
#endif
    return p6_forward(s->h, vr, nv, ar, na, ov, oa, ms);
}
const char* rt_last_error(void*) {
#ifdef P6DIT_USE_P13B_FP
#endif
    return p6_last_error();
}

}  // namespace

extern "C" bool p6dit_runtime_available() { return true; }

extern "C" const xpu_pipeline::P6DiTRuntime* p6dit_runtime() {
    static xpu_pipeline::P6DiTRuntime rt = [] {
        xpu_pipeline::P6DiTRuntime r;
        r.open = rt_open;
        r.close = rt_close;
        r.reset = rt_reset;
        r.upload = rt_upload;
        r.embed_batch = rt_embed_batch;
        r.text_rope = rt_text_rope;
        r.forward = rt_forward;
        r.forward_fp = nullptr;   // rt_forward dispatches to p13b when built
        r.rope_inv_freq = rt_rope_inv_freq;
        r.plan_device_bytes = rt_plan_device_bytes;
        r.last_error = rt_last_error;
        r.user = &g_state;
        return r;
    }();
    return &rt;
}
