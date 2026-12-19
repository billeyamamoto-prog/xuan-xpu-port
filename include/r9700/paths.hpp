#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

namespace r9700 {

inline std::string default_models_dir() {
    if (const char* env = std::getenv("H3_MODELS_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / "ComfyUI" / "models").string();
    }
    return "./models";
}

inline std::string default_tokenizer_dir() {
    if (const char* env = std::getenv("H3_TOKENIZER_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* mdir = std::getenv("H3_MODELS_DIR"); mdir && mdir[0] != '\0') {
        std::error_code ec;
        const auto cand = std::filesystem::path(mdir).parent_path() / "comfy" / "text_encoders" / "qwen25_tokenizer";
        if (std::filesystem::exists(cand, ec)) {
            return cand.string();
        }
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / "ComfyUI" / "comfy" / "text_encoders" / "qwen25_tokenizer").string();
    }
    return "./tokenizer/qwen25_tokenizer";
}

inline std::filesystem::path default_scratch_dir(const char* subdir = "r9700_h3_scratch") {
    auto append_sub = [&](const std::filesystem::path& root) {
        if (subdir && subdir[0] != '\0') {
            return root / subdir;
        }
        return root;
    };
    if (const char* scratch = std::getenv("H3_SCRATCH_DIR"); scratch && scratch[0] != '\0') {
        return append_sub(std::filesystem::path(scratch));
    }
    if (const char* tmp = std::getenv("TMPDIR"); tmp && tmp[0] != '\0') {
        return append_sub(std::filesystem::path(tmp));
    }
    std::error_code ec;
    std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    if (ec || base.empty()) {
        base = "/tmp";
    }
    return append_sub(base);
}

inline std::string default_input_dir() {
    if (const char* env = std::getenv("H3_INPUT_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* mdir = std::getenv("H3_MODELS_DIR"); mdir && mdir[0] != '\0') {
        return (std::filesystem::path(mdir).parent_path() / "input").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / "ComfyUI" / "input").string();
    }
    return "./input";
}

inline std::string default_python_exe() {
    if (const char* env = std::getenv("H3_PYTHON"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        std::error_code ec;
        const auto cand = std::filesystem::path(home) / "r9700_rocm10_env" / "bin" / "python3";
        if (std::filesystem::exists(cand, ec)) return cand.string();
    }
    return "python3";
}

} // namespace r9700
