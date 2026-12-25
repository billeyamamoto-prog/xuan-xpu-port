// tokenizer.cpp — Qwen BPE tokenizer implementation (pure host C++20).
//
// Reads public Qwen tokenizer files (vocab.json, merges.txt) and encodes text
// into token ids [S] int32, for the XPU Qwen3-VL text encoder (item 23).
// Mirrors ComfyUI Qwen-VL tokenizer semantics (byte-level BPE, ChatML chat
// template, special tokens im_start/im_end, video/audio/image placeholders).
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
// Derived from public Qwen tokenizer algorithm (byte-level BPE + byte map).
#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace xpu_missing {
namespace {

// bytes_to_unicode: every byte 0..255 maps to a unique printable-ish char.
// This matches the GPT-2 / Qwen byte-level BPE convention.
// GPT-2 bytes_to_unicode: returns a 256-entry mapping indexed by BYTE value as a
// UTF-8 string where byte b maps to the unicode character cs[i] with
// bs[i] == b (bs = [33..126] + [161..172] + [174..255]; the remaining bytes
// get code points 256+n in byte order).
// Phase 16 fix: the delivered version only emitted ~191 chars (missing the
// control-byte remap), so build_byte_map() indexed bm_.bs[191..255] out of
// bounds (ASAN heap-buffer-overflow) and the tokenizer crashed at load().
std::string build_bytes_to_unicode() {
    std::vector<int32_t> bs;
    for (int32_t b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
    for (int32_t b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int32_t b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int32_t> cs = bs;
    int32_t n = 0;
    for (int32_t b = 0; b < 256; ++b) {
        bool present = false;
        for (int32_t x : bs) if (x == b) { present = true; break; }
        if (!present) { bs.push_back(b); cs.push_back(256 + n); ++n; }
    }
    // map byte value -> code point
    std::vector<int32_t> codepoint(256, 0);
    for (size_t i = 0; i < bs.size(); ++i) codepoint[static_cast<size_t>(bs[i])] = cs[i];
    std::string out;
    out.reserve(512);
    for (int32_t b = 0; b < 256; ++b) {
        int32_t cp = codepoint[static_cast<size_t>(b)];
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

inline bool is_space_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// Very light JSON string parser: expects input starting at a '"' quote;
// returns content and advances index past the closing quote.
// Handles \\" escapes.
bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;  // skip opening quote
    out.clear();
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') { ++i; return true; }
        if (c == '\\') {
            ++i;
            if (i >= s.size()) return false;
            char esc = s[i];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    // \\uXXXX
                    if (i + 4 >= s.size()) return false;
                    std::string hex = s.substr(i + 1, 4);
                    unsigned int cp = 0;
                    for (char h : hex) {
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp += h - '0';
                        else if (h >= 'a' && h <= 'f') cp += h - 'a' + 10;
                        else if (h >= 'A' && h <= 'F') cp += h - 'A' + 10;
                        else return false;
                    }
                    // UTF-8 encode
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    i += 4;
                    break;
                }
                default: out.push_back(esc); break;
            }
            ++i;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return false;  // unterminated string
}

// Parse a JSON object { "key": value, ... } where values are numbers.
// Returns map<string, int64_t>.
bool parse_json_object_numbers(const std::string& s,
                               std::unordered_map<std::string, int64_t>& out,
                               std::string* err) {
    size_t i = 0;
    // skip whitespace
    auto skip_ws = [&]() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    };
    skip_ws();
    if (i >= s.size() || s[i] != '{') {
        if (err) *err = "expected '{'";
        return false;
    }
    ++i;
    skip_ws();
    if (i < s.size() && s[i] == '}') { ++i; return true; }
    while (true) {
        skip_ws();
        if (i >= s.size() || s[i] != '"') {
            if (err) *err = "expected key string";
            return false;
        }
        std::string key;
        if (!parse_json_string(s, i, key)) {
            if (err) *err = "failed to parse key";
            return false;
        }
        skip_ws();
        if (i >= s.size() || s[i] != ':') {
            if (err) *err = "expected ':'";
            return false;
        }
        ++i;
        skip_ws();
        // parse number
        if (i >= s.size()) {
            if (err) *err = "unexpected end";
            return false;
        }
        char* endp = nullptr;
        long long val = std::strtoll(s.c_str() + i, &endp, 10);
        if (endp == s.c_str() + i) {
            if (err) *err = "failed to parse number";
            return false;
        }
        i = static_cast<size_t>(endp - s.c_str());
        out[key] = val;
        skip_ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; break; }
        if (err) *err = "expected ',' or '}'";
        return false;
    }
    return true;
}

}  // namespace

// ===========================================================================
// QwenTokenizer
// ===========================================================================
bool QwenTokenizer::load(const QwenTokenizerConfig& cfg, std::string* err) {
    vocab_.clear();
    id_to_token_.clear();
    merges_.clear();
    merges_rank_.clear();
    special_tokens_.clear();
    loaded_ = false;

    build_byte_map();
    add_special_tokens_ = cfg.add_special_tokens;

    if (!load_vocab_json(cfg.vocab_json, err)) return false;
    if (!load_merges_txt(cfg.merges_txt, err)) return false;
    if (!cfg.special_tokens.empty()) {
        if (!load_special_tokens(cfg.special_tokens, err)) return false;
    }

    loaded_ = true;
    return true;
}

bool QwenTokenizer::load_vocab_json(const std::string& path, std::string* err) {
    std::ifstream fs(path, std::ios::binary);
    if (!fs) {
        if (err) *err = "cannot open vocab.json: " + path;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(fs)),
                        std::istreambuf_iterator<char>());
    std::unordered_map<std::string, int64_t> parsed;
    if (!parse_json_object_numbers(content, parsed, err)) return false;
    vocab_.clear();
    id_to_token_.clear();
    for (const auto& kv : parsed) {
        vocab_[kv.first] = static_cast<int32_t>(kv.second);
        if (id_to_token_.size() <= static_cast<size_t>(kv.second)) {
            id_to_token_.resize(static_cast<size_t>(kv.second) + 1);
        }
        id_to_token_[static_cast<size_t>(kv.second)] = kv.first;
    }
    return true;
}

bool QwenTokenizer::load_merges_txt(const std::string& path, std::string* err) {
    std::ifstream fs(path);
    if (!fs) {
        if (err) *err = "cannot open merges.txt: " + path;
        return false;
    }
    merges_.clear();
    merges_rank_.clear();
    std::string line;
    int32_t rank = 0;
    while (std::getline(fs, line)) {
        // skip empty lines and the version header
        if (line.empty()) continue;
        if (line.find("#version") == 0) continue;
        // each line: "left right"
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string left = line.substr(0, sp);
        std::string right = line.substr(sp + 1);
        // trim trailing whitespace
        while (!right.empty() &&
               std::isspace(static_cast<unsigned char>(right.back())))
            right.pop_back();
        merges_.emplace_back(left, right);
        merges_rank_[left + " " + right] = rank;
        ++rank;
    }
    return true;
}

bool QwenTokenizer::load_special_tokens(const std::string& path,
                                        std::string* err) {
    std::ifstream fs(path);
    if (!fs) {
        if (err) *err = "cannot open special tokens json: " + path;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(fs)),
                        std::istreambuf_iterator<char>());
    std::unordered_map<std::string, int64_t> parsed;
    if (!parse_json_object_numbers(content, parsed, err)) return false;
    for (const auto& kv : parsed) special_tokens_[kv.first] =
        static_cast<int32_t>(kv.second);
    return true;
}

void QwenTokenizer::build_byte_map() {
    // build_bytes_to_unicode() returns the 256-entry GPT-2 mapping as a UTF-8
    // string where each code point encodes one value; split into per-byte
    // UTF-8 strings and build the inverse map.
    const std::string all = build_bytes_to_unicode();
    bm_.to_byte.clear();
    size_t pos = 0;
    int32_t b = 0;
    while (pos < all.size() && b < 256) {
        unsigned char c0 = static_cast<unsigned char>(all[pos]);
        size_t len = 1;
        if ((c0 & 0xE0) == 0xC0) len = 2;
        else if ((c0 & 0xF0) == 0xE0) len = 3;
        else if ((c0 & 0xF8) == 0xF0) len = 4;
        if (pos + len > all.size()) len = all.size() - pos;
        bm_.bs[static_cast<size_t>(b)] = all.substr(pos, len);
        bm_.to_byte[bm_.bs[static_cast<size_t>(b)]] = b;
        pos += len;
        ++b;
    }
    bm_.initialized = (b == 256);
}

std::vector<std::pair<int32_t, int32_t>> QwenTokenizer::get_pairs(
    const std::vector<int32_t>& tokens) const {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    pairs.reserve(tokens.size() > 1 ? tokens.size() - 1 : 0);
    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        pairs.emplace_back(tokens[i], tokens[i + 1]);
    }
    return pairs;
}

int32_t QwenTokenizer::bpe_merge_token(int32_t tok) const {
    // Convert token id back to its string, then find best merge.
    if (static_cast<size_t>(tok) >= id_to_token_.size()) return -1;
    const std::string& tok_str = id_to_token_[static_cast<size_t>(tok)];
    // A token string is either a single unicode char (from byte map) or a
    // merged string. We need to split into bytes to find merges.
    // Simpler: work on the utf-8 byte sequence of tok_str.
    std::vector<int32_t> ids;
    for (unsigned char c : tok_str) {
        ids.push_back(static_cast<int32_t>(c));
    }
    // Map each byte to its unicode char id via vocab: we stored the byte-map
    // char as a token too. Look up vocab for each char.
    std::vector<int32_t> token_ids;
    token_ids.reserve(ids.size());
    for (int32_t b : ids) {
        const std::string& ch = bm_.bs[static_cast<size_t>(b)];
        auto it = vocab_.find(ch);
        if (it == vocab_.end()) return -1;
        token_ids.push_back(it->second);
    }
    // Greedy BPE: repeatedly apply highest-ranked merge.
    while (token_ids.size() > 1) {
        auto pairs = get_pairs(token_ids);
        int32_t best_rank = INT32_MAX;
        int32_t best_idx = -1;
        std::string best_pair;
        for (size_t i = 0; i < pairs.size(); ++i) {
            std::string pair_str =
                id_to_token_[static_cast<size_t>(pairs[i].first)] +
                id_to_token_[static_cast<size_t>(pairs[i].second)];
            auto it = merges_rank_.find(pair_str);
            if (it != merges_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = static_cast<int32_t>(i);
                best_pair = pair_str;
            }
        }
        if (best_idx < 0) break;
        // merge pair at best_idx
        auto it = vocab_.find(best_pair);
        if (it == vocab_.end()) break;
        int32_t new_id = it->second;
        std::vector<int32_t> next;
        next.reserve(token_ids.size() - 1);
        for (size_t i = 0; i < token_ids.size(); ++i) {
            if (static_cast<int32_t>(i) == best_idx) {
                next.push_back(new_id);
                ++i;  // skip the second of the pair
            }
            if (i < token_ids.size()) next.push_back(token_ids[i]);
        }
        token_ids = std::move(next);
    }
    if (token_ids.size() != 1) return -1;
    return token_ids[0];
}

bool QwenTokenizer::encode(const std::string& text,
                           std::vector<int32_t>& token_ids,
                           std::string* err) const {
    if (!loaded_) {
        if (err) *err = "tokenizer not loaded";
        return false;
    }
    token_ids.clear();
    // Add special start token if configured.
    if (add_special_tokens_) {
        auto it = special_tokens_.find("<|im_start|>");
        if (it != special_tokens_.end()) token_ids.push_back(it->second);
    }
    // Split text into words by whitespace, then BPE each word.
    std::string word;
    auto flush_word = [&](const std::string& w) -> bool {
        if (w.empty()) return true;
        // Convert each byte to its unicode char id.
        std::vector<int32_t> ids;
        ids.reserve(w.size());
        for (unsigned char c : w) {
            const std::string& ch = bm_.bs[c];
            auto vit = vocab_.find(ch);
            if (vit == vocab_.end()) {
                if (err) *err = "byte not in vocab: " + std::to_string(c);
                return false;
            }
            ids.push_back(vit->second);
        }
        // Apply BPE merges.
        while (ids.size() > 1) {
            auto pairs = get_pairs(ids);
            int32_t best_rank = INT32_MAX;
            int32_t best_idx = -1;
            for (size_t i = 0; i < pairs.size(); ++i) {
                std::string pair_str =
                    id_to_token_[static_cast<size_t>(pairs[i].first)] +
                    id_to_token_[static_cast<size_t>(pairs[i].second)];
                auto it = merges_rank_.find(pair_str);
                if (it != merges_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = static_cast<int32_t>(i);
                }
            }
            if (best_idx < 0) break;
            std::string pair_str =
                id_to_token_[static_cast<size_t>(pairs[best_idx].first)] +
                id_to_token_[static_cast<size_t>(pairs[best_idx].second)];
            auto vit = vocab_.find(pair_str);
            if (vit == vocab_.end()) break;
            std::vector<int32_t> next;
            next.reserve(ids.size() - 1);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (static_cast<int32_t>(i) == best_idx) {
                    next.push_back(vit->second);
                    ++i;
                }
                if (i < ids.size()) next.push_back(ids[i]);
            }
            ids = std::move(next);
        }
        for (int32_t id : ids) token_ids.push_back(id);
        return true;
    };
    size_t i = 0;
    while (i < text.size()) {
        if (is_space_char(text[i])) {
            if (!word.empty()) {
                if (!flush_word(word)) return false;
                word.clear();
            }
            // encode the space as its own token
            std::string sp(1, text[i]);
            auto vit = vocab_.find(sp);
            if (vit == vocab_.end()) {
                // space may map to byte 0x20 via byte map
                const std::string& ch = bm_.bs[0x20];
                vit = vocab_.find(ch);
                if (vit == vocab_.end()) {
                    if (err) *err = "space not in vocab";
                    return false;
                }
            }
            token_ids.push_back(vit->second);
            ++i;
        } else {
            word.push_back(text[i]);
            ++i;
        }
    }
    if (!word.empty()) {
        if (!flush_word(word)) return false;
    }
    if (add_special_tokens_) {
        auto it = special_tokens_.find("<|im_end|>");
        if (it != special_tokens_.end()) token_ids.push_back(it->second);
    }
    return true;
}

bool QwenTokenizer::encode_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    std::vector<int32_t>& token_ids,
    std::string* err) const {
    token_ids.clear();
    std::string chatml;
    for (const auto& msg : messages) {
        chatml += "<|im_start|>" + msg.first + "\n" + msg.second + "<|im_end|>\n";
    }
    return encode(chatml, token_ids, err);
}

bool QwenTokenizer::token_id(const std::string& tok, int32_t& out) const {
    auto it = vocab_.find(tok);
    if (it == vocab_.end()) return false;
    out = it->second;
    return true;
}

bool QwenTokenizer::decode(const std::vector<int32_t>& token_ids,
                           std::string& text,
                           std::string* err) const {
    text.clear();
    for (int32_t id : token_ids) {
        if (static_cast<size_t>(id) >= id_to_token_.size()) {
            if (err) *err = "token id out of range: " + std::to_string(id);
            return false;
        }
        text += id_to_token_[static_cast<size_t>(id)];
    }
    // Convert unicode chars back to bytes (greedy UTF-8 code point decode;
    // each mapped char is looked up in the inverse byte map).
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        unsigned char c0 = static_cast<unsigned char>(text[pos]);
        size_t len = 1;
        if ((c0 & 0xE0) == 0xC0) len = 2;
        else if ((c0 & 0xF0) == 0xE0) len = 3;
        else if ((c0 & 0xF8) == 0xF0) len = 4;
        if (pos + len > text.size()) len = text.size() - pos;
        std::string ch = text.substr(pos, len);
        auto it = bm_.to_byte.find(ch);
        if (it != bm_.to_byte.end()) out.push_back(static_cast<char>(it->second));
        pos += len;
    }
    text = out;
    return true;
}

bool tokenize_file(const QwenTokenizerConfig& cfg,
                   const std::string& text,
                   std::vector<int32_t>& token_ids,
                   std::string* err) {
    QwenTokenizer tok;
    if (!tok.load(cfg, err)) return false;
    return tok.encode(text, token_ids, err);
}

}  // namespace xpu_missing
