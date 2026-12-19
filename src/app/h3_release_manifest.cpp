#include "app/h3_release_manifest.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace r9700::app {
namespace {

namespace fs = std::filesystem;

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool has_forbidden_int4_marker(const std::string& text) {
    const std::string low = to_lower_ascii(text);
    for (const char* m : {"int4", "nf4", "fp4", "4bit", "q4_"}) {
        if (low.find(m) != std::string::npos) return true;
    }
    return false;
}

std::string fmt_f64(double v, int prec = 6) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << (std::isfinite(v) ? v : 0.0);
    return oss.str();
}

std::string serialize_string_array(const std::vector<std::string>& items) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << json_escape_manifest(items[i]) << "\"";
    }
    oss << "]";
    return oss.str();
}

void compute_alt_diff(const std::vector<double>& prof, double& even_avg, double& odd_avg, double& ratio) {
    double es = 0.0, os = 0.0;
    size_t en = 0, on = 0;
    for (size_t i = 0; i + 1 < prof.size(); ++i) {
        const double d = std::abs(prof[i + 1] - prof[i]);
        if ((i & 1U) == 0U) { es += d; ++en; } else { os += d; ++on; }
    }
    even_avg = en ? (es / static_cast<double>(en)) : 0.0;
    odd_avg = on ? (os / static_cast<double>(on)) : 0.0;
    ratio = std::max(even_avg, odd_avg) / (std::min(even_avg, odd_avg) + 0.05);
}

FrameQaReport analyze_rgb255_buffer(const std::vector<double>& rgb255, uint32_t width, uint32_t height) {
    FrameQaReport rep;
    rep.width = width;
    rep.height = height;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<double> col_prof(width, 0.0), row_prof(height, 0.0);

    double sum_y = 0.0, sum_y2 = 0.0, sum_s = 0.0, sum_s2 = 0.0;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * width + x) * 3;
            const double r = rgb255[idx], g = rgb255[idx + 1], b = rgb255[idx + 2];
            const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
            const double cmax = std::max({r, g, b}), cmin = std::min({r, g, b});
            const double sat = (cmax > 1e-9) ? ((cmax - cmin) / cmax) * 255.0 : 0.0;
            sum_y += luma; sum_y2 += luma * luma;
            sum_s += sat;  sum_s2 += sat * sat;
            col_prof[x] += luma;
            row_prof[y] += luma;
        }
    }

    const double inv_n = 1.0 / static_cast<double>(n_px);
    rep.luma_mean = sum_y * inv_n;
    rep.luma_std = std::sqrt(std::max(0.0, sum_y2 * inv_n - rep.luma_mean * rep.luma_mean));
    rep.sat_mean = sum_s * inv_n;
    rep.sat_std = std::sqrt(std::max(0.0, sum_s2 * inv_n - rep.sat_mean * rep.sat_mean));

    for (double& v : col_prof) v /= static_cast<double>(height);
    for (double& v : row_prof) v /= static_cast<double>(width);

    compute_alt_diff(col_prof, rep.col_even_diff, rep.col_odd_diff, rep.col2px_polarity_ratio);
    double even_rd = 0.0, odd_rd = 0.0;
    compute_alt_diff(row_prof, even_rd, odd_rd, rep.row2px_polarity_ratio);

    double comb_sum = 0.0;
    const uint32_t pairs = width / 2;
    for (uint32_t k = 0; k < pairs; ++k) comb_sum += std::abs(col_prof[2 * k] - col_prof[2 * k + 1]);
    rep.col_comb_diff = pairs ? (comb_sum / static_cast<double>(pairs)) : 0.0;

    double natural_grad = 0.0;
    if (width >= 5) {
        double grad_sum = 0.0;
        const uint32_t smooth_len = width - 3;
        for (uint32_t i = 0; i + 1 < smooth_len; ++i) {
            const double s0 = 0.25 * (col_prof[i] + col_prof[i + 1] + col_prof[i + 2] + col_prof[i + 3]);
            const double s1 = 0.25 * (col_prof[i + 1] + col_prof[i + 2] + col_prof[i + 3] + col_prof[i + 4]);
            grad_sum += std::abs(s1 - s0);
        }
        natural_grad = grad_sum / static_cast<double>(smooth_len - 1);
    }
    rep.col_comb_ratio = rep.col_comb_diff / (natural_grad + 0.25);

    if (!(rep.luma_mean >= 5.0 && rep.luma_mean <= 250.0)) rep.reasons.push_back("luma_mean out of [5, 250] (black/white screen)");
    if (rep.luma_std < 4.0) rep.reasons.push_back("luma_std < 4.0 (flat gray screen)");
    if (rep.sat_mean < 2.0 && rep.sat_std < 1.5) rep.reasons.push_back("dead monochrome chroma (sat_mean < 2.0, sat_std < 1.5)");
    if ((rep.col2px_polarity_ratio > 4.0 && std::max(rep.col_even_diff, rep.col_odd_diff) > 3.0) ||
        (rep.col_comb_diff > 4.0 && rep.col_comb_ratio > 4.0)) {
        rep.reasons.push_back("column 2px periodic grid/stripe artifact");
    }
    if (rep.row2px_polarity_ratio > 4.0 && std::max(even_rd, odd_rd) > 3.0) {
        rep.reasons.push_back("row 2px periodic grid/stripe artifact");
    }
    rep.passed = rep.reasons.empty();
    return rep;
}

}  // namespace

std::string json_escape_manifest(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 8);
    for (unsigned char c : raw) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

FrameQaReport inspect_frame_rgb_u8(const uint8_t* rgb, uint32_t width, uint32_t height) {
    if (!rgb || width < 4 || height < 4) {
        FrameQaReport bad;
        bad.width = width; bad.height = height;
        bad.reasons.push_back("invalid RGB U8 frame buffer or dimensions (<4x4)");
        return bad;
    }
    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    std::vector<double> buf(total);
    for (size_t i = 0; i < total; ++i) buf[i] = static_cast<double>(rgb[i]);
    return analyze_rgb255_buffer(buf, width, height);
}

FrameQaReport inspect_frame_rgb_f32(const float* rgb, uint32_t width, uint32_t height) {
    if (!rgb || width < 4 || height < 4) {
        FrameQaReport bad;
        bad.width = width; bad.height = height;
        bad.reasons.push_back("invalid RGB F32 frame buffer or dimensions (<4x4)");
        return bad;
    }
    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    std::vector<double> buf(total);
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(rgb[i])) {
            FrameQaReport bad;
            bad.width = width; bad.height = height; bad.has_nan_or_inf = true;
            bad.reasons.push_back("RGB F32 frame contains NaN or Inf");
            return bad;
        }
        buf[i] = std::clamp(static_cast<double>(rgb[i]), 0.0, 1.0) * 255.0;
    }
    return analyze_rgb255_buffer(buf, width, height);
}

AudioQaReport inspect_stereo_audio_f32(const float* samples, uint32_t channels, size_t samples_per_channel,
                                       uint32_t sample_rate, bool allow_silent) {
    AudioQaReport rep;
    rep.channels = channels; rep.num_samples = samples_per_channel; rep.sample_rate = sample_rate;
    if (!samples || channels != 2 || samples_per_channel == 0 || sample_rate == 0) {
        rep.reasons.push_back("invalid stereo audio buffer, channels != 2, or sample_rate == 0");
        return rep;
    }
    rep.duration_sec = static_cast<double>(samples_per_channel) / static_cast<double>(sample_rate);
    const size_t total = static_cast<size_t>(channels) * samples_per_channel;
    double sum_sq = 0.0, sum_val = 0.0, peak = 0.0;
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(samples[i])) {
            rep.has_nan_or_inf = true;
            rep.reasons.push_back("audio track contains NaN or Inf");
            return rep;
        }
        const double dv = static_cast<double>(samples[i]);
        sum_sq += dv * dv; sum_val += dv; peak = std::max(peak, std::abs(dv));
    }
    rep.rms = std::sqrt(sum_sq / static_cast<double>(total));
    rep.peak = peak;
    rep.dc_offset = std::abs(sum_val / static_cast<double>(total));
    if (!allow_silent && rep.rms < 1e-5) rep.reasons.push_back("audio rms < 1e-5 (silent track)");
    if (rep.peak > 1.05) rep.reasons.push_back("audio peak > 1.05 (unclamped clipping)");
    if (rep.dc_offset > 0.15) rep.reasons.push_back("audio dc_offset > 0.15");
    rep.passed = rep.reasons.empty();
    return rep;
}

ReleaseGateReport evaluate_four_stage_gate(const std::vector<StageGateMetrics>& stages) {
    ReleaseGateReport rep;
    static constexpr std::array<const char*, 4> kExpectedPrefix = {"stage_a", "stage_b", "stage_c", "stage_d"};
    static constexpr std::array<uint64_t, 4> kStageCeilingsMiB = {
        kStageABudgetLimitMiB, kStageBBudgetLimitMiB, kStageCBudgetLimitMiB, kStageDBudgetLimitMiB
    };
    if (stages.size() != 4) {
        rep.reasons.push_back("release gate requires exactly 4 stages (Stage A/B/C/D)");
        return rep;
    }
    bool order_ok = true, int4_clean = true;
    for (size_t i = 0; i < 4; ++i) {
        const StageGateMetrics& s = stages[i];
        if (to_lower_ascii(s.stage_id).rfind(kExpectedPrefix[i], 0) != 0) {
            order_ok = false;
            rep.reasons.push_back("stage order/id mismatch at index " + std::to_string(i));
        }
        if (s.used_int4 || has_forbidden_int4_marker(s.stage_id) ||
            has_forbidden_int4_marker(s.stage_name) || has_forbidden_int4_marker(s.precision_tag)) {
            int4_clean = false;
            rep.reasons.push_back(s.stage_id + ": forbidden INT4 quantization detected");
        }
        rep.total_pf_delta += s.pf_delta;
        if (s.pf_delta != 0) rep.reasons.push_back(s.stage_id + ": PF_DELTA != 0");
        rep.max_vmm_post_free_mib = std::max(rep.max_vmm_post_free_mib, s.vmm_post_free_mib);
        if (s.vmm_post_free_mib > kMaxPostFreeDeltaMiB) rep.reasons.push_back(s.stage_id + ": VMM Post-Free > 32 MiB");
        if (s.enabled) {
            if (!s.executed || !s.succeeded) rep.reasons.push_back(s.stage_id + ": stage failed or unexecuted");
            if (!s.vmm_released) rep.reasons.push_back(s.stage_id + ": VMM pool not released");
            if (!std::isfinite(s.elapsed_ms) || s.elapsed_ms <= 0.0 || s.elapsed_ms > s.max_elapsed_ms) {
                rep.reasons.push_back(s.stage_id + ": elapsed_ms invalid or exceeded ceiling");
            } else {
                rep.total_elapsed_ms += s.elapsed_ms;
            }
            const uint64_t cap = std::min(
                {s.vram_limit_mib ? s.vram_limit_mib : kStageCeilingsMiB[i], kStageCeilingsMiB[i], kMaxStageVramSafeMiB});
            rep.max_peak_vram_mib = std::max(rep.max_peak_vram_mib, s.peak_vram_mib);
            if (s.peak_vram_mib == 0 || s.peak_vram_mib > cap) {
                rep.reasons.push_back(s.stage_id + ": peak_vram_mib invalid or exceeded budget");
            }
        }
    }
    rep.stages_complete = order_ok;
    rep.zero_int4_verified = int4_clean;
    rep.passed = rep.reasons.empty();
    return rep;
}

bool finalize_release_manifest(ReleaseManifest& manifest) {
    manifest.gate = evaluate_four_stage_gate(manifest.stages);
    if (manifest.run_id.empty()) manifest.gate.reasons.push_back("run_id is empty");
    if (manifest.output_mp4_path.empty()) manifest.gate.reasons.push_back("output_mp4_path is empty");
    if (!manifest.frame_qa.passed) manifest.gate.reasons.push_back("frame_qa failed");
    if (!manifest.audio_qa.passed) manifest.gate.reasons.push_back("audio_qa failed");
    manifest.gate.passed = manifest.gate.reasons.empty();
    return manifest.gate.passed;
}

std::string serialize_release_manifest_json(const ReleaseManifest& m) {
    std::ostringstream oss;
    oss << "{\n  \"schema_version\": \"" << json_escape_manifest(m.schema_version)
        << "\",\n  \"build_version\": \"" << json_escape_manifest(m.build_version)
        << "\",\n  \"run_id\": \"" << json_escape_manifest(m.run_id)
        << "\",\n  \"output_mp4_path\": \"" << json_escape_manifest(m.output_mp4_path)
        << "\",\n  \"passed\": " << (m.gate.passed ? "true" : "false")
        << ",\n  \"zero_int4_verified\": " << (m.gate.zero_int4_verified ? "true" : "false")
        << ",\n  \"total_pf_delta\": " << m.gate.total_pf_delta
        << ",\n  \"max_vmm_post_free_mib\": " << m.gate.max_vmm_post_free_mib
        << ",\n  \"max_peak_vram_mib\": " << m.gate.max_peak_vram_mib
        << ",\n  \"total_elapsed_ms\": " << fmt_f64(m.gate.total_elapsed_ms, 3) << ",\n  \"stages\": [\n";
    for (size_t i = 0; i < m.stages.size(); ++i) {
        const auto& s = m.stages[i];
        oss << "    {\"stage_id\": \"" << json_escape_manifest(s.stage_id)
            << "\", \"stage_name\": \"" << json_escape_manifest(s.stage_name)
            << "\", \"precision_tag\": \"" << json_escape_manifest(s.precision_tag)
            << "\", \"enabled\": " << (s.enabled ? "true" : "false")
            << ", \"succeeded\": " << (s.succeeded ? "true" : "false")
            << ", \"used_int4\": " << (s.used_int4 ? "true" : "false")
            << ", \"elapsed_ms\": " << fmt_f64(s.elapsed_ms, 3)
            << ", \"peak_vram_mib\": " << s.peak_vram_mib
            << ", \"vmm_post_free_mib\": " << s.vmm_post_free_mib
            << ", \"pf_delta\": " << s.pf_delta << "}" << (i + 1 < m.stages.size() ? "," : "") << "\n";
    }
    oss << "  ],\n  \"frame_qa\": {\"passed\": " << (m.frame_qa.passed ? "true" : "false")
        << ", \"width\": " << m.frame_qa.width << ", \"height\": " << m.frame_qa.height
        << ", \"luma_mean\": " << fmt_f64(m.frame_qa.luma_mean, 3)
        << ", \"luma_std\": " << fmt_f64(m.frame_qa.luma_std, 3)
        << ", \"sat_mean\": " << fmt_f64(m.frame_qa.sat_mean, 3)
        << ", \"col2px_polarity_ratio\": " << fmt_f64(m.frame_qa.col2px_polarity_ratio, 4)
        << ", \"col_comb_diff\": " << fmt_f64(m.frame_qa.col_comb_diff, 4)
        << ", \"reasons\": " << serialize_string_array(m.frame_qa.reasons) << "},\n"
        << "  \"audio_qa\": {\"passed\": " << (m.audio_qa.passed ? "true" : "false")
        << ", \"channels\": " << m.audio_qa.channels << ", \"num_samples\": " << m.audio_qa.num_samples
        << ", \"rms\": " << fmt_f64(m.audio_qa.rms, 6) << ", \"peak\": " << fmt_f64(m.audio_qa.peak, 6)
        << ", \"reasons\": " << serialize_string_array(m.audio_qa.reasons) << "},\n"
        << "  \"gate_reasons\": " << serialize_string_array(m.gate.reasons) << "\n}\n";
    return oss.str();
}

bool write_release_manifest_atomic(const std::string& path, const ReleaseManifest& manifest, std::string* err) {
    if (path.empty()) { if (err) *err = "target manifest path is empty"; return false; }
    const fs::path target(path), tmp_path(path + ".tmp");
    std::error_code ec;
    if (target.has_parent_path() && !target.parent_path().empty()) {
        fs::create_directories(target.parent_path(), ec);
        if (ec) { if (err) *err = "failed to create parent directory: " + ec.message(); return false; }
    }
    const std::string payload = serialize_release_manifest_json(manifest);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) { if (err) *err = "failed to open temp manifest file: " + tmp_path.string(); return false; }
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close(); fs::remove(tmp_path, ec);
            if (err) *err = "failed writing temp manifest payload";
            return false;
        }
    }
    fs::rename(tmp_path, target, ec);
    if (ec) { fs::remove(tmp_path, ec); if (err) *err = "atomic rename failed: " + ec.message(); return false; }
    return true;
}

}  // namespace r9700::app
