// tokenizer.hpp — Qwen BPE tokenizer (pure host C++20, no GPU).
//
// Reads the public Qwen tokenizer files (vocab.json, merges.txt, optional
// tokenizer_config.json) and encodes text into token ids [S] int32 for the
// XPU Qwen3-VL text encoder.
//
// Phase 49 (item 141): gold-faithful implementation of the owner tokenizer
// pipeline (transformers Qwen2Tokenizer used by ComfyUI's MiniMax-H3
// tokenizer, vendor qwen25_tokenizer path):
//   1. NFC normalization (canonical decomposition + combining-class reorder +
//      canonical composition, including the Hangul algorithmic rules);
//   2. pre-tokenization with the Qwen2 regex
//      (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//       ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//      (Unicode \p{L}, \p{N}, \p{M}, \s; ASCII case-insensitive);
//   3. GPT-2 byte-level byte map (bytes_to_unicode);
//   4. BPE merges in rank order (lowest rank first, ties left to right);
//   5. special / added tokens matched literally before the normal pipeline
//      (split_special_tokens=false, normalized=false, lstrip/rstrip=false;
//      the longest match wins), per the HF `added_tokens` rules.
//
// The MiniMax-H3 text presentation is a RAW prompt (no chat template, no
// BOS/EOS, add_special_tokens=false).  `encode()` therefore behaves like the
// HF tokenizer with add_special_tokens=false; `encode_chat()` builds the
// vanilla Qwen2.5 ChatML template (system / user / assistant, optional
// generation prompt) and then encodes the text with the special tokens
// recognised by the added-token matcher.
//
// Original code, Apache-2.0.  Derived from the public Qwen tokenizer algorithm
// (byte-level BPE + byte map + Qwen2 pre-tokenizer regex).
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
    // 可選：tokenizer_config.json（added_tokens_decoder / added_tokens /
    // additional_special_tokens / eos_token / pad_token）。 若為空，會在
    // vocab_json 的目錄找 tokenizer_config.json；找不到時退回內建的特殊
    // token 表（Qwen2.5 的 <|endoftext|>=151643 … <|im_end|>=151645 等）並
    // 透過 special_tokens 檔案（若有）補齊。
    std::string special_tokens;   // 可選：特殊 token json（{"<|im_end|>": 151645}）
    bool add_special_tokens = false;  // Phase 49: 預設 false（MiniMax-H3 raw prompt）
    // Phase 49: 是否強制做 NFC 正規化（預設 true，等於 Qwen2Tokenizer 的
    // normalizer=NFC()）。
    bool nfc_normalize = true;
};

struct TokenizeResult {
    std::vector<int32_t> token_ids;  // [S]
    std::string error;
};

// Phase 49: one added/special token entry (literal match, like HF AddedToken).
struct QwenAddedToken {
    std::string content;
    int32_t id = -1;
    bool lstrip = false;
    bool rstrip = false;
    bool special = false;
};

class QwenTokenizer {
public:
    QwenTokenizer() = default;
    ~QwenTokenizer() = default;
    QwenTokenizer(const QwenTokenizer&) = delete;
    QwenTokenizer& operator=(const QwenTokenizer&) = delete;

    // Load vocab + merges (+ tokenizer_config.json / special tokens). Pure
    // host, no GPU.  Returns false and sets *err when a required file is
    // missing or malformed (fail-closed: no silent byte-level fallback).
    bool load(const QwenTokenizerConfig& cfg, std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    int32_t vocab_size() const noexcept { return static_cast<int32_t>(vocab_.size()); }

    // Encode plain text -> token ids (HF add_special_tokens=false semantics:
    // added/special tokens are matched literally inside the text; no BOS/EOS
    // is inserted).  Empty text -> empty vector.
    bool encode(const std::string& text,
                std::vector<int32_t>& token_ids,
                std::string* err = nullptr) const;

    // Encode plain text with BOS/EOS (add_special_tokens=true semantics):
    // prepends <|im_start|>? no — Qwen2 has bos_token=None; the owner config
    // has no BOS; eos_token=<|im_end|> is NOT appended by the fast tokenizer
    // (post_processor is None).  Kept for API compatibility: identical to
    // encode() when no bos/eos ids are configured; if `add_special_tokens`
    // was set in the config, encode() uses the legacy <|im_start|> head and
    // <|im_end|> tail.
    bool encode_add_special(const std::string& text,
                            std::vector<int32_t>& token_ids,
                            std::string* err = nullptr) const;

    // Encode chat messages (ChatML; vanilla Qwen2.5 template): the system
    // turn (default "You are a helpful assistant."), user/assistant turns,
    // and an optional "<|im_start|>assistant\n" generation prompt.  The
    // resulting text is encoded with added-token matching (so <|im_start|>
    // / <|im_end|> become their ids).
    bool encode_chat(const std::vector<std::pair<std::string, std::string>>& messages,
                     std::vector<int32_t>& token_ids,
                     std::string* err = nullptr,
                     bool add_generation_prompt = false) const;

    // Token id lookup (vocab or added tokens).
    bool token_id(const std::string& tok, int32_t& out) const;

    // Decode token ids -> text (byte-level decoder; added/special tokens
    // pass through as literal text like HF decode(skip_special_tokens=false)).
    bool decode(const std::vector<int32_t>& token_ids,
                std::string& text,
                std::string* err = nullptr) const;
    bool decode_with_options(const std::vector<int32_t>& token_ids,
                             std::string& text,
                             std::string* err,
                             bool skip_special) const;

    // ---- Phase 49 additive introspection (tests / tooling) ----
    const std::vector<QwenAddedToken>& added_tokens() const noexcept {
        return added_tokens_;
    }
    // Encode with HF-style control: when skip_special is true, added tokens
    // matched in the text are dropped from the output (decoder
    // skip_special_tokens); checkpoint ids in the text are never produced
    // unless they appear literally.
    bool encode_with_options(const std::string& text,
                             std::vector<int32_t>& token_ids,
                             std::string* err,
                             bool skip_special) const;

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
    bool load_tokenizer_config(const std::string& path, std::string* err);
    bool load_special_tokens(const std::string& path, std::string* err);
    void build_byte_map();
    void rebuild_added_index();

    // Phase 49 pipeline pieces (p49_qwen_tokenizer.inc.cpp).
    std::string normalize_nfc(const std::string& text) const;
    void pre_tokenize(const std::string& norm,
                      std::vector<std::pair<size_t, size_t>>& spans) const;
    void bpe_segment(const std::string& piece, std::vector<int32_t>& out) const;

    std::unordered_map<std::string, int32_t> vocab_;   // token string -> id
    std::vector<std::string> id_to_token_;             // id -> token string
    std::vector<std::pair<std::string, std::string>> merges_;  // (left, right) in order
    std::unordered_map<std::string, int32_t> merges_rank_;     // "left\x1fright" -> rank
    std::unordered_map<std::string, int32_t> special_tokens_;  // special -> id (legacy table)
    std::vector<QwenAddedToken> added_tokens_;
    // longest-match index: first byte -> candidate added tokens (sorted by
    // content length descending)
    std::unordered_map<unsigned char, std::vector<int32_t>> added_by_first_;
    ByteMap bm_;
    bool loaded_ = false;
    bool add_special_tokens_ = false;   // from QwenTokenizerConfig::add_special_tokens
    bool nfc_normalize_ = true;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t empty_fallback_id_ = -1;   // owner pad placeholder for empty text
};

// Convenience: tokenize a file or stdin-like prompt.
bool tokenize_file(const QwenTokenizerConfig& cfg,
                   const std::string& text,
                   std::vector<int32_t>& token_ids,
                   std::string* err = nullptr);

}  // namespace xpu_missing
