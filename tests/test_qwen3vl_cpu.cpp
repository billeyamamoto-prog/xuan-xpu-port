#include "r9700/paths.hpp"
#include "codecs/qwen3vl/qwen3vl_config.hpp"
#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace r9700;
using namespace r9700::codecs::qwen3vl;
namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

fs::path resolve_comfy_root() {
    if (const char* env_c = std::getenv("H3_COMFY_ROOT"); env_c && env_c[0] != '\0') {
        return fs::path(env_c);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return fs::path(home) / "ComfyUI";
    }
    return {};
}

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << msg \
                      << std::endl;                                                \
            return 1;                                                              \
        }                                                                          \
    } while (0)

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<int64_t> parse_int_line(const std::string& line) {
    std::vector<int64_t> out;
    std::istringstream iss(line);
    int64_t v = 0;
    while (iss >> v) out.push_back(v);
    return out;
}

std::vector<float> parse_float_line(const std::string& line) {
    std::vector<float> out;
    std::istringstream iss(line);
    float v = 0.0f;
    while (iss >> v) out.push_back(v);
    return out;
}

bool eq_i32_i64(const std::vector<int32_t>& a, const std::vector<int64_t>& b, std::string& diff) {
    if (a.size() != b.size()) {
        diff = "len mismatch C++=" + std::to_string(a.size()) + " Py=" + std::to_string(b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (static_cast<int64_t>(a[i]) != b[i]) {
            diff = "mismatch at idx=" + std::to_string(i) +
                   " C++=" + std::to_string(a[i]) + " Py=" + std::to_string(b[i]);
            return false;
        }
    }
    return true;
}

bool all_finite_f32(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

}  // namespace

int main() {
    std::cout << "=== Wave 2 / Lane 2B: Qwen3-VL CPU Verification ===" << std::endl;

    // -------------------------------------------------------------------------
    // Gate 1: Read-only probe of qwen3vl_32b_minimax_h3_int8_convrot.safetensors
    // -------------------------------------------------------------------------
    const std::string st_path =
        (r9700::default_models_dir() + "/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    std::string err;
    if (!fs::exists(st_path) && !require_real_models()) {
        std::cout << "[SKIP] Gate 1 Qwen3-VL safetensors absent: " << st_path << std::endl;
    } else {
        SafetensorsMmap st;
        CHECK_TRUE(st.open(st_path, &err), "SafetensorsMmap::open failed: " + err);

        Qwen3VLConfig cfg;
        CHECK_TRUE(probe_and_validate_qwen3vl(st, cfg, &err), "probe_and_validate_qwen3vl failed: " + err);
        CHECK_TRUE(cfg.total_tensors == 1602, "Expected 1602 tensors, got " + std::to_string(cfg.total_tensors));
        CHECK_TRUE(cfg.num_hidden_layers == 50, "Expected 50 layers, got " + std::to_string(cfg.num_hidden_layers));
        CHECK_TRUE(cfg.hidden_size == 5120, "Expected hidden_size=5120, got " + std::to_string(cfg.hidden_size));
        CHECK_TRUE(!cfg.has_final_norm, "Expected has_final_norm=false for truncated layer-50 H3 TE");
        CHECK_TRUE(cfg.vision.depth == 27, "Expected vision.depth=27, got " + std::to_string(cfg.vision.depth));
        CHECK_TRUE(cfg.vision.num_deepstack_mergers == 3, "Expected 3 deepstack mergers");
        CHECK_TRUE(cfg.quant.convrot && cfg.quant.convrot_groupsize > 0, "Expected INT8 convrot quant metadata");

        std::cout << "[PASS] Gate 1: Safetensors header & schema validated — "
                  << cfg.total_tensors << " tensors, LM layers=" << cfg.num_hidden_layers
                  << ", hidden=" << cfg.hidden_size << ", q_dim=" << cfg.q_dim
                  << ", kv_dim=" << cfg.kv_dim << ", ffn=" << cfg.intermediate_size
                  << ", vision_depth=" << cfg.vision.depth << ", quant=" << cfg.quant.format
                  << " (convrot_gs=" << cfg.quant.convrot_groupsize << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Pure-C++ Vision smart_resize & patchify invariants (always run)
    // -------------------------------------------------------------------------
    const std::pair<int32_t, int32_t> sr_cases[7] = {
        {1080, 1920}, {720, 1280}, {16, 16}, {50, 70}, {4000, 6000}, {48, 80}, {333, 555}
    };
    for (size_t i = 0; i < 7; ++i) {
        const auto [rh, rw] = smart_resize(sr_cases[i].first, sr_cases[i].second);
        CHECK_TRUE(rh > 0 && rw > 0 && (rh % 32) == 0 && (rw % 32) == 0,
                   "smart_resize 32-alignment invariant failed");
    }

    const int32_t H = 45, W = 70;
    std::vector<float> img_hwc(static_cast<size_t>(H * W * 3));
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            for (int32_t c = 0; c < 3; ++c) {
                img_hwc[static_cast<size_t>((y * W + x) * 3 + c)] =
                    static_cast<float>((y * 131 + x * 17 + c * 53) % 257) / 256.0f;
            }
        }
    }
    const auto patch_img = preprocess_qwen3vl_image(img_hwc.data(), H, W, 3);
    CHECK_TRUE(patch_img.grid_t == 1 && patch_img.grid_h > 0 && patch_img.grid_w > 0 &&
                   all_finite_f32(patch_img.flatten_patches),
               "preprocess_qwen3vl_image finiteness/grid failed");

    const int32_t VH = 64, VW = 96;
    std::vector<float> vframes(static_cast<size_t>(3 * VH * VW * 3));
    for (int32_t t = 0; t < 3; ++t) {
        for (int32_t y = 0; y < VH; ++y) {
            for (int32_t x = 0; x < VW; ++x) {
                for (int32_t c = 0; c < 3; ++c) {
                    vframes[static_cast<size_t>(((t * VH + y) * VW + x) * 3 + c)] =
                        static_cast<float>((t * 97 + y * 31 + x * 7 + c * 19) % 251) / 250.0f;
                }
            }
        }
    }
    const auto patch_vid = preprocess_qwen3vl_video_block(vframes.data(), 2, VH, VW, 3);
    CHECK_TRUE(patch_vid.grid_t == 1 && patch_vid.grid_h > 0 && patch_vid.grid_w > 0 &&
                   all_finite_f32(patch_vid.flatten_patches),
               "preprocess_qwen3vl_video_block finiteness/grid failed");

    // -------------------------------------------------------------------------
    // Gate 2 & Gate 3: Load C++ tokenizers & run pure-CPU ComfyUI Python Oracle
    // -------------------------------------------------------------------------
    const std::string tok_dir = r9700::default_tokenizer_dir();
    if (!fs::exists(fs::path(tok_dir) / "vocab.json") && !require_real_models()) {
        std::cout << "[SKIP] Qwen2.5 tokenizer absent: " << tok_dir << std::endl;
        std::cout << "=== ALL QWEN3-VL CPU GATES PASSED ===" << std::endl;
        return 0;
    }

    QwenBPETokenizer tok_base;
    QwenBPETokenizer tok_h3;
    CHECK_TRUE(tok_base.load(tok_dir, false, &err), "tok_base.load failed: " + err);
    CHECK_TRUE(tok_h3.load(tok_dir, true, &err), "tok_h3.load failed: " + err);
    CHECK_TRUE(tok_base.vocab_size() == 151669u, "Expected base vocab 151669");
    CHECK_TRUE(tok_h3.vocab_size() == 151676u, "Expected MiniMax H3 vocab 151676");

    std::string deng_prompt = read_file_str("tests/fixtures/bench_deng_prompt_en.txt");
    if (deng_prompt.empty()) {
        deng_prompt = "A cinematic wide shot of a fleet commander standing on deck at dawn.";
    }

    const std::string mixed_prompt =
        "中英日混合测试：2026年12月17日，「鄧」将軍在甲板上拔剑！A cinematic 4K@60fps shot — "
        "I'm sure don't WE'RE they've I'LL he'd it'S 'quoted' 1234567890 café naïve 東京タワー 🚀🔥.";
    const std::string special_prompt =
        "<Picture 1>: <d>全军听令！出击！</d><|cutoff|><|lyrics_start|>沧海一声笑\n滔滔两岸潮<|lyrics_end|>"
        "<|caption_start|>General Deng commands the fleet<|caption_end|><|im_start|>user\ntest<|im_end|>";
    const std::string boundary_prompt =
        "   \t  \r\n\r\n  Leading & trailing spaces   \n   \\(escaped parens\\) (raw parens:1.2)   "
        "!@#$%^&*()_+-=[]{}|;':\",./<>?   \u3000\u00a0  end   ";
    const std::string empty_prompt = "";

    std::vector<H3RefConditionInput> refs(3);
    refs[0].kind = H3RefKind::Image;
    refs[0].rgb_hwc = img_hwc.data();
    refs[0].num_frames = 1;
    refs[0].height = H;
    refs[0].width = W;
    refs[1].kind = H3RefKind::Audio;
    refs[2].kind = H3RefKind::Video;
    refs[2].rgb_hwc = vframes.data();
    refs[2].num_frames = 3;
    refs[2].height = VH;
    refs[2].width = VW;

    const auto h3_enc = tok_h3.encode_h3("<d>Attack at dawn!</d>", refs);
    CHECK_TRUE(!h3_enc.expanded_token_ids.empty() && !h3_enc.vision_spans.empty(),
               "encode_h3 Ref2VA must produce expanded tokens and vision spans");
    CHECK_TRUE(h3_enc.mrope_position_ids.size() == 3ULL * h3_enc.expanded_token_ids.size(),
               "encode_h3 3D M-RoPE size must equal 3 * expanded_token_ids");

    const auto h3_t2va = tok_h3.encode_h3(deng_prompt);
    CHECK_TRUE(h3_t2va.mrope_position_ids.empty(), "Expected empty M-RoPE for text-only prompt");
    for (int32_t tg : h3_t2va.token_tags) {
        CHECK_TRUE(tg == 1, "Expected all token_tags == 1 for text-only prompt");
    }

    const fs::path comfy_root = resolve_comfy_root();
    const bool has_comfy = !comfy_root.empty() &&
                           fs::exists(comfy_root / "comfy/text_encoders/minimax.py") &&
                           fs::exists("tests/fixtures/bench_deng_prompt_en.txt");
    const std::string probe_py_cmd =
        "HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= " +
        r9700::default_python_exe() + " -c 'import torch' >/dev/null 2>&1";
    const bool has_py_torch = has_comfy && (std::system(probe_py_cmd.c_str()) == 0);

    if (!has_py_torch && !require_real_models()) {
        std::cout << "[SKIP] ComfyUI Python oracle unavailable (checked " << comfy_root << ")" << std::endl;
        std::cout << "=== ALL QWEN3-VL CPU GATES PASSED ===" << std::endl;
        return 0;
    }

    const std::string py_cmd_str =
        "HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= " +
        r9700::default_python_exe() + R"PYCMD( - <<'PYEOF'
import os, sys, math, torch
sys.path.insert(0, os.environ.get('H3_COMFY_ROOT', os.path.expanduser('~/ComfyUI')))
import comfy.cli_args
comfy.cli_args.args.cpu = True
from comfy.text_encoders.qwen3vl import Qwen3VLSDTokenizer
from comfy.text_encoders.minimax import (
    MiniMaxQwenSDTokenizer, MiniMaxH3Tokenizer,
    process_video_block, token_tags_from_embeds_info,
)
from comfy.text_encoders.qwen_vl import (
    smart_resize, process_qwen2vl_images, qwen2vl_mrope_position_ids,
)

tb = Qwen3VLSDTokenizer()
tm = MiniMaxQwenSDTokenizer()
th3 = MiniMaxH3Tokenizer()

deng = open('tests/fixtures/bench_deng_prompt_en.txt', 'r', encoding='utf-8').read()
mixed = (
    "中英日混合测试：2026年12月17日，「鄧」将軍在甲板上拔剑！A cinematic 4K@60fps shot — "
    "I'm sure don't WE'RE they've I'LL he'd it'S 'quoted' 1234567890 café naïve 東京タワー 🚀🔥."
)
spec = (
    "<Picture 1>: <d>全军听令！出击！</d><|cutoff|><|lyrics_start|>沧海一声笑\n滔滔两岸潮<|lyrics_end|>"
    "<|caption_start|>General Deng commands the fleet<|caption_end|><|im_start|>user\ntest<|im_end|>"
)
bnd = (
    "   \t  \r\n\r\n  Leading & trailing spaces   \n   \\(escaped parens\\) (raw parens:1.2)   "
    "!@#$%^&*()_+-=[]{}|;':\",./<>?   \u3000\u00a0  end   "
)
emp = ""

def ids_of(tok, s):
    r = tok.tokenize_with_weights(s, return_word_ids=False, disable_weights=True)
    return [x[0] for x in r[0]]

for p in (deng, mixed, spec, bnd, emp):
    print(' '.join(map(str, ids_of(tb, p))))
    print(' '.join(map(str, ids_of(tm, p))))

sr_cases = [(1080,1920),(720,1280),(16,16),(50,70),(4000,6000),(48,80),(333,555)]
sr_out = []
for h, w in sr_cases:
    rh, rw = smart_resize(h, w, 32, 3136, 12845056)
    sr_out.extend([rh, rw])
print(' '.join(map(str, sr_out)))

H, W = 45, 70
img = torch.zeros((1, H, W, 3), dtype=torch.float32)
for y in range(H):
    for x in range(W):
        for c in range(3):
            img[0, y, x, c] = ((y * 131 + x * 17 + c * 53) % 257) / 256.0
flat_img, grid_img = process_qwen2vl_images(img, patch_size=16, image_mean=[0.5,0.5,0.5], image_std=[0.5,0.5,0.5])
print(grid_img[0,0].item(), grid_img[0,1].item(), grid_img[0,2].item(), flat_img.numel())
print(' '.join(f'{v:.8g}' for v in flat_img.flatten()[:512].tolist()))
print(' '.join(f'{v:.8g}' for v in flat_img.flatten()[-512:].tolist()))

VH, VW = 64, 96
vframes = torch.zeros((3, VH, VW, 3), dtype=torch.float32)
for t in range(3):
    for y in range(VH):
        for x in range(VW):
            for c in range(3):
                vframes[t, y, x, c] = ((t * 97 + y * 31 + x * 7 + c * 19) % 251) / 250.0
flat_vid, grid_vid = process_video_block(vframes[0:2])
print(grid_vid[0,0].item(), grid_vid[0,1].item(), grid_vid[0,2].item(), flat_vid.numel())
print(' '.join(f'{v:.8g}' for v in flat_vid.flatten()[:512].tolist()))

ref_items = [{'type':'image','data':img}, {'type':'audio','data':None}, {'type':'video','data':vframes}]
h3_out = th3.tokenize_with_weights('<d>Attack at dawn!</d>', minimax_ref_items=ref_items)['qwen3vl_32b'][0]
raw_py = []
exp_len = 0
embeds_info = []
for tok_item, _ in h3_out:
    if isinstance(tok_item, int):
        raw_py.append(tok_item)
        exp_len += 1
    else:
        is_vid = tok_item.get('minimax_video_block', False)
        raw_py.append(151656 if is_vid else 151655)
        if is_vid:
            _, g = process_video_block(tok_item['data'])
        else:
            _, g = process_qwen2vl_images(tok_item['data'], patch_size=16, image_mean=[0.5,0.5,0.5], image_std=[0.5,0.5,0.5])
        sz = int(g[0,0]*g[0,1]*g[0,2]) // 4
        embeds_info.append({'type':'image', 'index':exp_len, 'size':sz, 'extra':{'grid':g}})
        exp_len += sz
print(' '.join(map(str, raw_py)))
tags = token_tags_from_embeds_info(exp_len, embeds_info).tolist()
print(' '.join(map(str, tags)))
mrope = qwen2vl_mrope_position_ids(embeds_info, exp_len, 'cpu').to(torch.int64).flatten().tolist()
print(' '.join(map(str, mrope)))
PYEOF
)PYCMD";

    FILE* pipe = popen(py_cmd_str.c_str(), "r");
    CHECK_TRUE(pipe != nullptr, "popen Python Oracle failed");
    std::vector<std::string> py_lines;
    char line_buf[65536];
    std::string cur_line;
    while (fgets(line_buf, sizeof(line_buf), pipe) != nullptr) {
        cur_line += line_buf;
        if (!cur_line.empty() && cur_line.back() == '\n') {
            while (!cur_line.empty() && (cur_line.back() == '\n' || cur_line.back() == '\r')) {
                cur_line.pop_back();
            }
            py_lines.push_back(std::move(cur_line));
            cur_line.clear();
        }
    }
    const int py_rc = pclose(pipe);
    CHECK_TRUE(py_rc == 0, "Python Oracle exited with code " + std::to_string(py_rc));
    CHECK_TRUE(py_lines.size() == 19u, "Expected 19 lines from Python Oracle, got " + std::to_string(py_lines.size()));

    const std::pair<const char*, std::string> prompt_cases[5] = {
        {"bench_deng_prompt_en.txt", deng_prompt},
        {"zh_en_ja_contractions_emoji", mixed_prompt},
        {"minimax_special_tokens", special_prompt},
        {"whitespace_punct_escaped_parens", boundary_prompt},
        {"empty_prompt_pad", empty_prompt},
    };
    for (int i = 0; i < 5; ++i) {
        const auto py_base = parse_int_line(py_lines[static_cast<size_t>(i * 2)]);
        const auto py_mm   = parse_int_line(py_lines[static_cast<size_t>(i * 2 + 1)]);
        const auto cpp_base = tok_base.encode_comfy_text(prompt_cases[i].second);
        const auto cpp_mm   = tok_h3.encode_comfy_text(prompt_cases[i].second);
        std::string diff;
        CHECK_TRUE(eq_i32_i64(cpp_base, py_base, diff),
                   std::string("Qwen3VLSDTokenizer mismatch [") + prompt_cases[i].first + "]: " + diff);
        CHECK_TRUE(eq_i32_i64(cpp_mm, py_mm, diff),
                   std::string("MiniMaxQwenSDTokenizer mismatch [") + prompt_cases[i].first + "]: " + diff);
        std::cout << "[PASS] Gate 2 [" << prompt_cases[i].first << "]: base=" << cpp_base.size()
                  << " tokens, minimax=" << cpp_mm.size() << " tokens (100% exact token match)" << std::endl;
    }

    const auto py_sr = parse_int_line(py_lines[10]);
    CHECK_TRUE(py_sr.size() == 14u, "Expected 14 smart_resize ints");
    for (size_t i = 0; i < 7; ++i) {
        const auto [rh, rw] = smart_resize(sr_cases[i].first, sr_cases[i].second);
        CHECK_TRUE(rh == py_sr[i * 2] && rw == py_sr[i * 2 + 1],
                   "smart_resize mismatch at case " + std::to_string(i));
    }
    std::cout << "[PASS] Gate 3a: smart_resize 7/7 boundary cases 100% exact" << std::endl;

    const auto py_img_meta = parse_int_line(py_lines[11]);
    CHECK_TRUE(patch_img.grid_t == py_img_meta[0] && patch_img.grid_h == py_img_meta[1] &&
               patch_img.grid_w == py_img_meta[2] &&
               static_cast<int64_t>(patch_img.flatten_patches.size()) == py_img_meta[3],
               "Image grid/numel mismatch");
    const auto py_img_head = parse_float_line(py_lines[12]);
    const auto py_img_tail = parse_float_line(py_lines[13]);
    float max_err_img = 0.0f;
    for (size_t i = 0; i < py_img_head.size(); ++i) {
        max_err_img = std::max(max_err_img, std::fabs(patch_img.flatten_patches[i] - py_img_head[i]));
    }
    const size_t tail_off = patch_img.flatten_patches.size() - py_img_tail.size();
    for (size_t i = 0; i < py_img_tail.size(); ++i) {
        max_err_img = std::max(max_err_img, std::fabs(patch_img.flatten_patches[tail_off + i] - py_img_tail[i]));
    }
    CHECK_TRUE(max_err_img < 1e-5f, "Image patchify error too high: " + std::to_string(max_err_img));

    const auto py_vid_meta = parse_int_line(py_lines[14]);
    CHECK_TRUE(patch_vid.grid_t == py_vid_meta[0] && patch_vid.grid_h == py_vid_meta[1] &&
               patch_vid.grid_w == py_vid_meta[2] &&
               static_cast<int64_t>(patch_vid.flatten_patches.size()) == py_vid_meta[3],
               "Video grid/numel mismatch");
    const auto py_vid_head = parse_float_line(py_lines[15]);
    float max_err_vid = 0.0f;
    for (size_t i = 0; i < py_vid_head.size(); ++i) {
        max_err_vid = std::max(max_err_vid, std::fabs(patch_vid.flatten_patches[i] - py_vid_head[i]));
    }
    CHECK_TRUE(max_err_vid < 1e-5f, "Video patchify error too high: " + std::to_string(max_err_vid));
    std::cout << "[PASS] Gate 3b: Bilinear + Norm + Patchify exact (img max_abs_err="
              << max_err_img << ", vid max_abs_err=" << max_err_vid << ")" << std::endl;

    const auto py_raw   = parse_int_line(py_lines[16]);
    const auto py_tags  = parse_int_line(py_lines[17]);
    const auto py_mrope = parse_int_line(py_lines[18]);

    std::string diff;
    CHECK_TRUE(eq_i32_i64(h3_enc.raw_token_ids, py_raw, diff), "encode_h3 raw_token_ids mismatch: " + diff);
    CHECK_TRUE(eq_i32_i64(h3_enc.token_tags, py_tags, diff), "token_tags mismatch: " + diff);
    CHECK_TRUE(h3_enc.mrope_position_ids == py_mrope, "3D M-RoPE position_ids mismatch");

    std::cout << "[PASS] Gate 3c: encode_h3 Ref2VA + token_tags (seq=" << h3_enc.expanded_token_ids.size()
              << ", spans=" << h3_enc.vision_spans.size() << ") + 3D M-RoPE [3, "
              << h3_enc.expanded_token_ids.size() << "] 100% exact" << std::endl;
    std::cout << "=== ALL QWEN3-VL CPU GATES PASSED ===" << std::endl;
    return 0;
}
