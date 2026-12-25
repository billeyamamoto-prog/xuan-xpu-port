// tokenizer.hpp — Qwen BPE tokenizer (pure host C++20, no GPU).
//
// Reads public Qwen tokenizer files (vocab.json, merges.txt) and encodes text
// into token ids [S] int32, for the XPU Qwen3-VL text encoder (item 23).
// Mirrors ComfyUI Qwen-VL tokenizer semantics (byte-level BPE, ChatML chat
// template, special tokens im_start/im_end, video/audio/image placeholders).
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
// Derived from public Qwen tokenizer algorithm (byte-level BPE + byte map).
#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include <utility>

namespace xpu_missing {

struct QwenTokenizerConfig {
    std::string vocab_json;       // 公開 vocab.json 路徑
    std::string merges_txt;       // 公開 merges.txt 路徑
    std::string special_tokens;   // 可選：特殊 token json
    bool add_special_tokens = true;
};

struct TokenizeResult {
    std::vector<int32_t> token_ids;  // [S]
    std::string error;
};

class QwenTokenizer {
public:
    QwenTokenizer() = default;
    ~QwenTokenizer() = default;
    QwenTokenizer(const QwenTokenizer&) = delete;
    QwenTokenizer& operator=(const QwenTokenizer&) = delete;

    // Load vocab + merges (+ special tokens). Pure host, no GPU.
    bool load(const QwenTokenizerConfig& cfg, std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    int32_t vocab_size() const noexcept { return static_cast<int32_t>(vocab_.size()); }

    // Encode plain text -> token ids.
    bool encode(const std::string& text,
                std::vector<int32_t>& token_ids,
                std::string* err = nullptr) const;

    // Encode chat messages (ChatML) -> token ids.
    bool encode_chat(const std::vector<std::pair<std::string, std::string>>& messages,
                     std::vector<int32_t>& token_ids,
                     std::string* err = nullptr) const;

    // Token id lookup (for special tokens).
    bool token_id(const std::string& tok, int32_t& out) const;

    // Decode token ids -> text (best-effort, for debugging).
    bool decode(const std::vector<int32_t>& token_ids,
                std::string& text,
                std::string* err = nullptr) const;

private:
    struct ByteMap {
        // bytes_to_unicode / unicode_to_bytes for byte-level BPE.
        // Phase 16: the GPT-2 mapping assigns code points >= 0x100 to some
        // bytes, so the mapped char cannot be a single byte. Store one UTF-8
        // string per byte value plus the inverse map (UTF-8 string -> byte).
        std::array<std::string, 256> bs;   // byte -> UTF-8 char
        std::unordered_map<std::string, int32_t> to_byte;  // UTF-8 char -> byte
        bool initialized = false;
    };

    bool load_vocab_json(const std::string& path, std::string* err);
    bool load_merges_txt(const std::string& path, std::string* err);
    bool load_special_tokens(const std::string& path, std::string* err);
    void build_byte_map();

    std::vector<std::pair<int32_t, int32_t>> get_pairs(const std::vector<int32_t>& tokens) const;
    int32_t bpe_merge_token(int32_t tok) const;

    std::unordered_map<std::string, int32_t> vocab_;   // token string -> id
    std::vector<std::string> id_to_token_;             // id -> token string
    std::vector<std::pair<std::string, std::string>> merges_;  // (left, right) in order
    std::unordered_map<std::string, int32_t> merges_rank_;     // merge -> rank
    std::unordered_map<std::string, int32_t> special_tokens_;  // special -> id
    ByteMap bm_;
    bool loaded_ = false;
    bool add_special_tokens_ = true;   // from QwenTokenizerConfig::add_special_tokens
};

// Convenience: tokenize a file or stdin-like prompt.
bool tokenize_file(const QwenTokenizerConfig& cfg,
                   const std::string& text,
                   std::vector<int32_t>& token_ids,
                   std::string* err = nullptr);

}  // namespace xpu_missing
