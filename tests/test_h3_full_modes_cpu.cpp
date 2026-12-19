#include "r9700/paths.hpp"
#include "models/h3/h3_full_modes.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace r9700;
using namespace r9700::models::h3;
namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << #cond \
                      << std::endl;                                               \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

struct FakeTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string raw_bytes;
};

void pwrite_all(int fd, const void* buf, size_t len, off_t offset) {
    const char* p = static_cast<const char*>(buf);
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = ::pwrite(fd, p, rem, offset);
        CHECK(n > 0);
        p += n;
        rem -= static_cast<size_t>(n);
        offset += n;
    }
}

void write_fake_st(const std::string& path, const std::string& meta_json, const std::vector<FakeTensorSpec>& ts) {
    std::string hdr = "{";
    bool first = true;
    if (!meta_json.empty()) { hdr += "\"__metadata__\":" + meta_json; first = false; }
    uint64_t off = 0;
    std::vector<std::pair<uint64_t, std::string>> patches;
    for (const auto& t : ts) {
        if (!first) hdr += ",";
        first = false;
        uint64_t nb = t.raw_bytes.size();
        if (nb == 0) {
            nb = (t.dtype == "I8" || t.dtype == "U8") ? 1ULL : ((t.dtype == "BF16" || t.dtype == "F16") ? 2ULL : 4ULL);
            for (int64_t d : t.shape) nb *= static_cast<uint64_t>(d);
        }
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(t.shape[i]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
        if (!t.raw_bytes.empty()) patches.emplace_back(off, t.raw_bytes);
        off += nb;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    const uint64_t data_base = 8 + hlen;
    const uint64_t total_size = data_base + off;

    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    CHECK(fd >= 0);
    pwrite_all(fd, &hlen, 8, 0);
    pwrite_all(fd, hdr.data(), hdr.size(), 8);
    CHECK(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
    for (const auto& [poff, bytes] : patches) {
        pwrite_all(fd, bytes.data(), bytes.size(), static_cast<off_t>(data_base + poff));
    }
    CHECK(::close(fd) == 0);
}

void test_modes_canvas_and_temporal() {
    H3GenerationMode gm{};
    CHECK(parse_h3_generation_mode("T2VA", gm) && gm == H3GenerationMode::T2VA);
    CHECK(parse_h3_generation_mode("fl2va", gm) && gm == H3GenerationMode::FL2VA);
    CHECK(parse_h3_generation_mode("Ref2VA", gm) && gm == H3GenerationMode::Ref2VA);
    CHECK(parse_h3_generation_mode("h3_image", gm) && gm == H3GenerationMode::H3Image);

    const std::pair<int32_t, int32_t> canvases[] = {{960, 544}, {1280, 704}, {768, 1344}, {1920, 1088}};
    const std::pair<int32_t, int32_t> lengths[] = {{5, 5}, {120, 124}, {124, 124}, {240, 243}, {243, 243}, {360, 362}, {362, 362}};
    for (auto [w, h] : canvases) {
        for (auto [in_l, exp_l] : lengths) {
            H3FullModeSpec sp;
            sp.mode = H3GenerationMode::T2VA;
            sp.width = w; sp.height = h; sp.length = in_l;
            H3ValidatedModePlan plan;
            CHECK(validate_h3_full_mode_spec(sp, plan));
            CHECK(plan.aligned_width == w && plan.aligned_height == h && plan.temporal.frame_count == exp_l);
            int32_t k = (exp_l - 5) / 17;
            CHECK(plan.temporal.video_latent_t == 2 + 5 * k && plan.video_latent_shape[3] == h / 16 && plan.video_latent_shape[4] == w / 16);
        }
    }
    H3FullModeSpec bad; bad.width = 950; bad.height = 544;
    H3ValidatedModePlan bp;
    CHECK(!validate_h3_full_mode_spec(bad, bp));
    bad.auto_align_canvas = true;
    CHECK(validate_h3_full_mode_spec(bad, bp) && bp.aligned_width == 960);

    H3FullModeSpec img_sp; img_sp.mode = H3GenerationMode::H3Image; img_sp.width = 0; img_sp.height = 0;
    CHECK(validate_h3_full_mode_spec(img_sp, bp) && bp.aligned_width == 2048 && bp.temporal.audio_latent_t == 0);
    std::cout << "[PASS] T2VA / H3Image & 32-aligned WxH & 17k+5 (5s=124, 10s=243, 15s=362) verified\n";
}

void test_ref2va_multimodal() {
    for (auto sm : {H3RefImageSizeMode::Match, H3RefImageSizeMode::Max}) {
        H3FullModeSpec sp;
        sp.mode = H3GenerationMode::Ref2VA;
        sp.width = 960; sp.height = 544; sp.length = 124; sp.ref_image_size = sm;
        sp.ref_images = {{3000, 2000, nullptr, 0}, {1600, 1600, nullptr, 0}};
        sp.ref_videos = {{1920, 1080, 60, true, 90, nullptr, 0, nullptr, 0}};
        sp.ref_audios = {{80, nullptr, 0}};
        sp.prompt = "<Picture 1> and <Picture 2> follow <Audio 1><Video 1> with standalone <Audio 2>";
        H3ValidatedModePlan plan;
        CHECK(validate_h3_full_mode_spec(sp, plan));
        CHECK(plan.ref_presentation.size() == 5);
        CHECK(plan.ref_presentation[0].tag == "<Picture 1>" && plan.ref_presentation[1].tag == "<Picture 2>");
        CHECK(plan.ref_presentation[2].tag == "<Audio 1>" && plan.ref_presentation[3].tag == "<Video 1>");
        CHECK(plan.ref_presentation[4].tag == "<Audio 2>");
        if (sm == H3RefImageSizeMode::Max) CHECK(plan.ref_presentation[0].scaled_height >= 1984);
        else CHECK(plan.ref_presentation[0].scaled_width <= 960);
        CHECK(plan.ref_blocks.size() == 4 && plan.ref_blocks[2].kind == H3RefBlockKind::VideoAudio);
        CHECK(plan.pos_layout.target_origin_t > double(sp.text_len));
    }
    H3FullModeSpec bad; bad.mode = H3GenerationMode::Ref2VA; bad.ref_images = {{1024, 1024, nullptr, 0}}; bad.prompt = "<Picture 2>";
    H3ValidatedModePlan p2;
    CHECK(!validate_h3_full_mode_spec(bad, p2));
    std::cout << "[PASS] Ref2VA (<Picture i> + <Audio j><Video k> + standalone <Audio j>, match/max) verified\n";
}

void test_fl2va_guides_and_reinject() {
    const int32_t lh = 34, lw = 60, vt = 37, at = 207;
    const size_t pl = size_t(lh) * lw;
    std::vector<float> fl(24 * pl, 0.25f), ll(24 * pl, -0.5f), mvl(48 * pl, 0.75f), mal(64 * 40, 0.125f);
    H3FullModeSpec sp;
    sp.mode = H3GenerationMode::FL2VA; sp.width = 960; sp.height = 544; sp.length = 124;
    sp.guides = {
        H3GuideSpec::first_frame(fl.data(), fl.size()),
        H3GuideSpec::add_guide(39, 10, 40, mvl.data(), mvl.size(), mal.data(), mal.size()),
        H3GuideSpec::last_frame(ll.data(), ll.size()),
    };
    H3ValidatedModePlan plan;
    CHECK(validate_h3_full_mode_spec(sp, plan) && plan.keyframes.size() == 3);
    CHECK(plan.keyframes[0].resolved_frame_index == 0 && plan.keyframes[1].video_latent_t == 2 && plan.keyframes[2].resolved_frame_index == 123);

    H3KeyframeReinjectState rst;
    CHECK(build_h3_keyframe_reinject_state(vt, lh, lw, at, plan.keyframes, rst));
    CHECK(rst.has_masked_video && rst.has_masked_audio && !rst.video_patch_row_mask.empty() && !rst.audio_row_mask.empty());
    std::vector<float> vn(24 * vt * pl, 1.0f), vx(24 * vt * pl, 2.0f), an(64 * at, 1.0f), ax(64 * at, 2.0f);
    CHECK(reinject_h3_keyframe_latents_step(rst, 0.5f, 12.0f, 3.0f, vn.data(), vx.data(), an.data(), ax.data()));
    CHECK(std::fabs(vx[0] - (0.5f * 0.25f + 0.5f * 1.0f)) < 1e-5f && std::fabs(vx[5 * pl] - 2.0f) < 1e-5f);

    std::vector<float> tr(8, 9.0f), cr(4, 3.0f), pk;
    uint8_t um[3] = {0, 1, 1};
    CHECK(pack_h3_rows_with_cond_mask(tr.data(), 2, cr.data(), 1, um, 4, pk) && pk[0] == 3.0f && pk[4] == 9.0f);
    std::cout << "[PASS] FL2VA first/last + AddGuide(frame_idx) + Reinject verified\n";
}

void test_multilora_cfg_and_twopass() {
    std::vector<std::string> raw = {"--lora /models/style_v1.safetensors:0.75", "/models/detail_bf16.safetensors:-0.25"};
    std::vector<H3LoraSpec> loras;
    CHECK(parse_h3_lora_specs(raw, loras) && loras.size() == 2 && std::fabs(loras[0].strength - 0.75f) < 1e-6f);
    H3LoraSpec turbo;
    CHECK(parse_h3_lora_spec((r9700::default_models_dir() + "/loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0"), turbo) && turbo.is_turbo);

    H3FullModeSpec sp;
    sp.mode = H3GenerationMode::Ref2VA; sp.width = 960; sp.height = 544; sp.length = 124;
    sp.cfg = 3.5f; sp.negative_prompt = "blurry"; sp.loras = loras;
    sp.ref_images = {{1280, 720, nullptr, 0}}; sp.prompt = "<Picture 1> talking";
    sp.controlnet.enabled = true; sp.controlnet.start_percent = 0.0f; sp.controlnet.end_percent = 0.8f;
    sp.twopass.enabled = true; sp.twopass.stage2_steps = 4; sp.twopass.stage2_denoise = 0.50f;
    sp.twopass.stage2_lock_audio = true; sp.twopass.stage2_loras = {turbo};

    H3ValidatedModePlan plan;
    CHECK(validate_h3_full_mode_spec(sp, plan) && plan.cfg_plan.enabled && plan.neg_layout.has_value() && plan.controlnet_active);
    const auto& tp = *plan.twopass_plan;
    CHECK(tp.stage2_width == 1920 && tp.stage2_height == 1088 && tp.stage2_sample_cfg.lock_audio);
    CHECK(std::fabs(tp.stage2_sample_cfg.denoise - 0.50f) < 1e-6f && tp.requires_lora_refold_before_b2);
    CHECK(tp.vram_stages.size() == 5 && tp.max_peak_vram_mib <= 32768.0);
    float vc[2] = {2.0f, 4.0f}, vu[2] = {1.0f, 2.0f}, vo[2] = {}, ac[2] = {1.0f, 1.0f}, au[2] = {}, ao[2] = {5.0f, 5.0f};
    combine_h3_cfg_velocity_av(vc, vu, vo, 2, ac, au, ao, 2, 3.0f, true);
    CHECK(std::fabs(vo[0] - 4.0f) < 1e-5f && ao[0] == 0.0f);
    std::cout << "[PASS] Multi-LoRA + CFG>1 + Two-Pass B1->C->B2(1088p Turbo denoise=0.50 lock_audio)->D verified\n";
}

void test_probes_and_quant_redline(const std::string& scratch) {
    const std::string root = r9700::default_models_dir();
    const std::tuple<std::string, bool, bool> real_dits[] = {
        {root + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors", false, true},
        {root + "/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors", false, true},
        {root + "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", true, true},
        {root + "/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", true, false},
    };
    int real_cnt = 0;
    for (const auto& [p, exp_pruned, exp_aud] : real_dits) {
        if (!fs::exists(p)) continue;
        H3DitVariantInfo info;
        CHECK(probe_h3_dit_variant(p, info));
        CHECK(info.num_layers == 50 && info.hidden_size == 5376 && info.num_attention_heads == 56 && info.text_dim == 5120);
        CHECK(info.adaln_is_pruned == exp_pruned && info.has_audio_stream == exp_aud && info.is_int8_quantized && info.is_convrot);
        ++real_cnt;
        std::cout << "  [REAL DiT] " << info.variant_tag << " hidden=" << info.hidden_size << " heads=" << info.num_attention_heads
                  << " pruned=" << info.adaln_is_pruned << " pdd=" << info.pdd_steps << "\n";
    }
    if (real_cnt == 0 && !require_real_models()) {
        std::cout << "[SKIP] real DiT checkpoints not present in " << root << "\n";
    } else {
        CHECK(real_cnt >= 1);
    }

    std::string real_cn = root + "/model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors";
    if (fs::exists(real_cn)) {
        H3FunControlNetSchema cs;
        CHECK(probe_h3_fun_controlnet(real_cn, cs));
        CHECK(cs.num_control_blocks == 10 && cs.contains_layers_0_10_20_30_40 && cs.hidden_size == 5376);
        CHECK(cs.has_control_proj_in && cs.first_block_has_before_proj && cs.all_blocks_have_after_proj && cs.inpaint_post_norm);
        std::cout << "  [REAL ControlNet] blocks=" << cs.num_control_blocks << " L0/10/20/30/40=1 in_dim=" << cs.control_in_dim << "\n";
    }
    std::string real_iv = root + "/vae/minimax_h3_image_vae_fp16.safetensors";
    if (fs::exists(real_iv)) {
        H3ImageVaeSchema vs;
        CHECK(probe_h3_image_vae(real_iv, vs));
        CHECK(vs.has_encoder && vs.has_decoder && vs.latent_channels == 24 && vs.decoder_num_layers == 24 && vs.spatial_compression == 16);
        std::cout << "  [REAL ImageVAE] latent_c=" << vs.latent_channels << " dec_layers=" << vs.decoder_num_layers << " reg_tok=" << vs.num_register_tokens << "\n";
    }
    std::string real_q4 = root + "/text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors";
    if (fs::exists(real_q4)) {
        SafetensorsMmap q4m;
        CHECK(q4m.open(real_q4) && !validate_lossless_quant_safetensors(q4m, real_q4));
    }

    // Dynamic probe for 5120 & H3.1 6144 + synthetic FunControlNet v1 (5 blocks -> 0,10,20,30,40) + INT4 rejection
    for (auto [hid, heads, layers] : std::vector<std::tuple<int32_t, int32_t, int32_t>>{{5120, 40, 50}, {6144, 48, 60}}) {
        std::string p = scratch + "/synth_" + std::to_string(hid) + ".safetensors";
        std::vector<FakeTensorSpec> ts = {{"video_patch_proj.weight", "F32", {hid, 96}, ""}, {"audio_patch_proj.weight", "F32", {hid, 32}, ""}, {"rope.inv_freq", "F32", {16}, ""}};
        for (int i = 0; i < layers; ++i) {
            std::string b = "blocks." + std::to_string(i) + ".";
            ts.push_back({b + "mlp.fc2.weight", "I8", {hid, hid * 3}, ""});
            ts.push_back({b + "attn.out_proj.weight", "I8", {hid, heads * 128}, ""});
            ts.push_back({b + "attn.q_norm.weight", "BF16", {128}, ""});
            ts.push_back({b + "adaln_proj.linear.weight", "I8", {hid * 18, hid / 2}, ""});
        }
        write_fake_st(p, "", ts);
        H3DitVariantInfo di;
        CHECK(probe_h3_dit_variant(p, di) && di.hidden_size == hid && di.num_attention_heads == heads && di.num_layers == layers);
        CHECK(fs::remove(p));
    }
    H3LoraSpec bl; CHECK(!parse_h3_lora_spec("/tmp/lora_awq_gptq.safetensors:1.0", bl));
    std::string q4p = scratch + "/bad_q4.safetensors", q4j = "{\"format\":\"int4_blockwise\"}";
    write_fake_st(q4p, "", {{"blocks.0.mlp.fc2.weight", "I8", {5120, 13824}, ""}, {"blocks.0.mlp.fc2.comfy_quant", "U8", {int64_t(q4j.size())}, q4j}});
    H3DitVariantInfo bd; CHECK(!probe_h3_dit_variant(q4p, bd));
    CHECK(fs::remove(q4p));
    std::cout << "[PASS] Real disk H3/ControlNet/ImageVAE + dynamic 5120 & H3.1(6144) + INT4/AWQ/GPTQ rejection verified\n";
}

} // namespace

int main() {
    const fs::path scratch_path = r9700::default_scratch_dir("test_h3_full_modes_cpu");
    struct ScratchGuard {
        fs::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } guard{scratch_path};
    const std::string scratch = scratch_path.string();
    fs::create_directories(scratch);
    test_modes_canvas_and_temporal();
    test_ref2va_multimodal();
    test_fl2va_guides_and_reinject();
    test_multilora_cfg_and_twopass();
    test_probes_and_quant_redline(scratch);
    std::cout << "ALL P1_FULL_MODES_v3 CPU TESTS PASSED!\n";
    return 0;
}
