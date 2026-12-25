// tokenizer.cpp — Qwen BPE tokenizer implementation (pure host C++20).
//
// Reads the public Qwen tokenizer files (vocab.json, merges.txt, optional
// tokenizer_config.json) and encodes text into token ids [S] int32 for the
// XPU Qwen3-VL text encoder.
//
// Phase 49 (item 141): gold-faithful implementation of the owner tokenizer
// pipeline (transformers Qwen2Tokenizer as used by the owner ComfyUI
// MiniMaxH3Tokenizer on the vendor qwen25_tokenizer files):
//   NFC -> Qwen2 regex pre-tokenization -> GPT-2 byte map -> BPE merges
//   (rank order), with HF added/special tokens matched literally first.
// See tokenizer.hpp for the full description.
//
// Original code, Apache-2.0.  Derived from the public Qwen tokenizer algorithm
// (byte-level BPE + byte map + Qwen2 pre-tokenizer regex).
#include "tokenizer.hpp"
#include "qwen3vl_unicode_tables.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace xpu_missing {
namespace {

// bytes_to_unicode: every byte 0..255 maps to a unique printable-ish char.
// This matches the GPT-2 / Qwen byte-level BPE convention.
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

// ---------------------------------------------------------------------------
// Small JSON helpers (vocab.json is a flat {string: number} object; the
// tokenizer_config.json fields we need are read with a tiny scanner).
// ---------------------------------------------------------------------------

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
                    // \\uXXXX (UTF-16 code unit; surrogate pairs combined)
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
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < s.size() &&
                        s[i + 1] == '\\' && s[i + 2] == 'u') {
                        unsigned int lo = 0;
                        bool ok = true;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[i + 3 + k];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo += h - '0';
                            else if (h >= 'a' && h <= 'f') lo += h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') lo += h - 'A' + 10;
                            else { ok = false; break; }
                        }
                        if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                    }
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

void skip_ws_json(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

// Skip one JSON value (used to walk objects/arrays we do not need).
bool skip_json_value(const std::string& s, size_t& i) {
    skip_ws_json(s, i);
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') { std::string tmp; return parse_json_string(s, i, tmp); }
    if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 0;
        while (i < s.size()) {
            char d = s[i];
            if (d == '"') { std::string tmp; if (!parse_json_string(s, i, tmp)) return false; continue; }
            if (d == open) ++depth;
            else if (d == close) { --depth; if (depth == 0) { ++i; return true; } }
            ++i;
        }
        return false;
    }
    // number / true / false / null
    if (!(std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' ||
          c == 't' || c == 'f' || c == 'n')) return false;
    while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i])) &&
           s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
}

std::string dir_of(const std::string& file) {
    size_t slash = file.find_last_of('/');
    return slash == std::string::npos ? std::string() : file.substr(0, slash + 1);
}

bool read_file(const std::string& path, std::string& content) {
    std::ifstream fs(path, std::ios::binary);
    if (!fs) return false;
    content.assign((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
    return true;
}

// ---------------------------------------------------------------------------
// UTF-8 helpers (invalid bytes are passed through as opaque code points so
// the tokenizer is total on arbitrary byte strings).
// ---------------------------------------------------------------------------
size_t utf8_decode(const std::string& s, size_t pos, uint32_t& cp) {
    // Decode one UTF-8 code point at s[pos].  Invalid sequences (stray
    // continuation bytes, truncated or over-long forms) yield the single
    // byte as an opaque code point and advance by 1 (total function).
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) { cp = c0; return pos + 1; }
    size_t len;
    if (c0 >= 0xC2 && c0 <= 0xDF) len = 2;
    else if (c0 >= 0xE0 && c0 <= 0xEF) len = 3;
    else if (c0 >= 0xF0 && c0 <= 0xF4) len = 4;
    else { cp = c0; return pos + 1; }          // 0x80..0xC1 / 0xF5..0xFF: opaque
    if (pos + len > s.size()) { cp = c0; return pos + 1; }
    uint32_t out = c0 & (len == 2 ? 0x1Fu : (len == 3 ? 0x0Fu : 0x07u));
    for (size_t k = 1; k < len; ++k) {
        const unsigned char c = static_cast<unsigned char>(s[pos + k]);
        if ((c & 0xC0) != 0x80) { cp = c0; return pos + 1; }
        out = (out << 6) | (c & 0x3Fu);
    }
    cp = out;
    return pos + len;
}

void utf8_append(std::string& out, uint32_t cp) {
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
}

std::vector<uint32_t> to_codepoints(const std::string& s) {
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    for (size_t pos = 0; pos < s.size();) {
        uint32_t cp = 0;
        size_t n = utf8_decode(s, pos, cp);
        cps.push_back(cp);
        pos = n;
    }
    return cps;
}

std::string from_codepoints(const std::vector<uint32_t>& cps) {
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) utf8_append(out, cp);
    return out;
}

// ---------------------------------------------------------------------------
// NFC (Unicode Standard Annex #15): canonical decomposition + canonical
// ordering + canonical composition (incl. Hangul algorithmic rules).
// ---------------------------------------------------------------------------
uint8_t canonical_ccc(uint32_t cp) {
    const auto& t = qwen_ucd::kCcc;
    size_t lo = 0, hi = qwen_ucd::kCcc_n;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (cp < t[mid].cp) hi = mid;
        else if (cp > t[mid].cp) lo = mid + 1;
        else return t[mid].ccc;
    }
    return 0;
}

void canonical_decompose(uint32_t cp, std::vector<uint32_t>& out) {
    // Hangul syllable decomposition (SBase 0xAC00 .. SBase+11171).
    const uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
    const uint32_t LCount = 19, VCount = 21, TCount = 28;
    const uint32_t NCount = VCount * TCount;      // 588
    const uint32_t SCount = LCount * NCount;      // 11172
    if (cp >= SBase && cp < SBase + SCount) {
        uint32_t sindex = cp - SBase;
        uint32_t l = LBase + sindex / NCount;
        uint32_t v = VBase + (sindex % NCount) / TCount;
        uint32_t t = TBase + sindex % TCount;
        out.push_back(l);
        out.push_back(v);
        if (t != TBase) out.push_back(t);
        return;
    }
    // Canonical (non-compatibility) decomposition table lookup.
    const auto& t = qwen_ucd::kCanonDecomp;
    size_t lo = 0, hi = qwen_ucd::kCanonDecomp_n;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (cp < t[mid].cp) hi = mid;
        else if (cp > t[mid].cp) lo = mid + 1;
        else {
            // Recursively decompose the parts (they may decompose further).
            if (t[mid].b == 0) {
                // 1-char canonical decomposition (singleton).
                canonical_decompose(t[mid].a, out);
            } else {
                canonical_decompose(t[mid].a, out);
                canonical_decompose(t[mid].b, out);
                if (t[mid].c != 0) canonical_decompose(t[mid].c, out);
            }
            return;
        }
    }
    out.push_back(cp);
}

bool canonical_compose_pair(uint32_t a, uint32_t b, uint32_t& out) {
    // Hangul composition (L + V -> LV, LV + T -> LVT).
    const uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
    const uint32_t LCount = 19, VCount = 21, TCount = 28;
    const uint32_t NCount = VCount * TCount;
    const uint32_t SCount = LCount * NCount;
    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount) {
        uint32_t lindex = a - LBase;
        uint32_t vindex = b - VBase;
        out = SBase + (lindex * VCount + vindex) * TCount;
        return true;
    }
    if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 &&
        b > TBase && b < TBase + TCount) {
        out = a + (b - TBase);
        return true;
    }
    const auto& t = qwen_ucd::kCanonComp;
    size_t lo = 0, hi = qwen_ucd::kCanonComp_n;
    // Table is sorted by (a, b): binary search for the exact pair.
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        const qwen_ucd::CompEntry& e = t[mid];
        if (a < e.a || (a == e.a && b < e.b)) {
            hi = mid;                                   // key < e -> go left
        } else if (a > e.a || (a == e.a && b > e.b)) {
            lo = mid + 1;                               // key > e -> go right
        } else {
            out = e.c;
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Qwen2 pre-tokenizer regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?
//   \p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// Matches are produced left-to-right by the regex's leftmost-first rule
// (the alternative order below).  The Split(behavior="isolated") pre-tokenizer
// emits every match and every unmatched run as separate pieces (i.e. one
// piece per `find_iter` match plus the gaps).
// ---------------------------------------------------------------------------
inline bool qr_is_L(uint32_t c) { return qwen_ucd::is_L(c); }
inline bool qr_is_N(uint32_t c) { return qwen_ucd::is_N(c); }
inline bool qr_is_space(uint32_t c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
    if (c == 0x85 || c == 0xA0 || c == 0x1680) return true;
    if (c >= 0x2000 && c <= 0x200A) return true;
    if (c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return true;
    return false;
}
inline uint32_t qr_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; }
inline bool qr_is_punct(uint32_t c) { return !qr_is_space(c) && !qr_is_L(c) && !qr_is_N(c); }

// (?i:'s|'t|'re|'ve|'m|'ll|'d) at position i: returns match length (0 = none).
size_t qr_contraction_len(const std::vector<uint32_t>& cps, size_t i) {
    if (cps[i] != '\'') return 0;
    size_t r = cps.size() - i - 1;
    if (r < 1) return 0;
    uint32_t a = qr_lower(cps[i + 1]);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (r >= 2) {
        uint32_t b = qr_lower(cps[i + 2]);
        if (a == 'r' && b == 'e') return 3;
        if (a == 'v' && b == 'e') return 3;
        if (a == 'l' && b == 'l') return 3;
    }
    return 0;
}

// Length of the regex match starting exactly at position i (0 = no match).
size_t qwen_regex_match_at(const std::vector<uint32_t>& cps, size_t i) {
    const size_t n = cps.size();
    if (i >= n) return 0;
    // alt 1: contractions
    if (size_t k = qr_contraction_len(cps, i)) return k;
    // alt 2: [^\r\n\p{L}\p{N}]?\p{L}+
    // Greedy: try consuming the optional class, then require >= 1 letter
    // (backtracking drops the optional char if the following char is not a
    // letter and the optional class was consumed).
    {
        size_t j = i;
        uint32_t c = cps[j];
        if (!(c == '\r' || c == '\n') && !qr_is_L(c) && !qr_is_N(c)) ++j;
        if (j < n && qr_is_L(cps[j])) {
            size_t e = j;
            while (e < n && qr_is_L(cps[e])) ++e;
            return e - i;
        }
        // No letter after the optional class: the alternative fails (the
        // optional char is NOT consumed).
    }
    // alt 3: \p{N}
    if (qr_is_N(cps[i])) return 1;
    // alt 4: ?[^\s\p{L}\p{N}]+[\r\n]*
    {
        size_t j = i;
        if (cps[j] == ' ') ++j;
        if (j < n && qr_is_punct(cps[j])) {
            size_t e = j;
            while (e < n && qr_is_punct(cps[e])) ++e;
            while (e < n && (cps[e] == '\r' || cps[e] == '\n')) ++e;
            return e - i;
        }
        // If cps[i] == ' ' and the next char is not punctuation, this
        // alternative fails entirely (the optional ' ' is not consumed).
    }
    // alt 5: \s*[\r\n]+ (note: \s* here excludes \r\n since [\r\n]+ follows
    // the greedy \s* that may consume them; regex's greedy \s* backtracks so
    // the [\r\n]+ matches at least one char -> the whole run of
    // whitespace ending in a \r/\n runs is one piece).
    {
        size_t j = i;
        while (j < n && qr_is_space(cps[j])) ++j;
        // \s* greedy to j; [\r\n]+ needs at least one \r or \n at or after the
        // backtrack point.  Match = i..e where e is the end of the trailing
        // run of \r/\n within the whitespace run if the whitespace run
        // contains \r or \n.
        if (j > i) {
            size_t cr = i;
            while (cr < j && !(cps[cr] == '\r' || cps[cr] == '\n')) ++cr;
            if (cr < j) {
                // \s* can cover i..cr (all whitespace), then [\r\n]+ covers
                // the \r\n run starting at cr (greedy over the remaining
                // whitespace up to j as long as it is \r or \n).
                size_t e = cr;
                while (e < j && (cps[e] == '\r' || cps[e] == '\n')) ++e;
                // The remaining j-e chars are whitespace that is neither \r
                // nor \n: regex \s* before [\r\n]+ cannot skip them, so the
                // match is i..e?  No: \s* is greedy and would consume them,
                // then [\r\n]+ needs a \r/\n after j; backtracking to cr
                // works only if everything cr..e is \r/\n.  So the match is
                // i..e (any trailing non-\r\n whitespace before the \r\n run
                // is part of \s*).
                return e - i;
            }
        }
    }
    // alt 6: \s+(?!\S)
    {
        size_t e = i;
        while (e < n && qr_is_space(cps[e])) ++e;
        if (e > i) {
            // Greedy \s+ then backtrack: valid when the position is at end of
            // input or the next char is whitespace.
            size_t t = e;
            while (t > i && t < n && !qr_is_space(cps[t])) --t;
            if (t > i) return t - i;
        }
    }
    // alt 7: \s+
    {
        size_t e = i;
        while (e < n && qr_is_space(cps[e])) ++e;
        if (e > i) return e - i;
    }
    return 0;
}

}  // namespace
}  // namespace xpu_missing

namespace xpu_missing {

// ===========================================================================
// QwenTokenizer
// ===========================================================================
bool QwenTokenizer::load(const QwenTokenizerConfig& cfg, std::string* err) {
    vocab_.clear();
    id_to_token_.clear();
    merges_.clear();
    merges_rank_.clear();
    special_tokens_.clear();
    added_tokens_.clear();
    added_by_first_.clear();
    loaded_ = false;
    bos_id_ = -1;
    eos_id_ = -1;

    build_byte_map();
    add_special_tokens_ = cfg.add_special_tokens;
    nfc_normalize_ = cfg.nfc_normalize;

    if (cfg.vocab_json.empty() || cfg.merges_txt.empty()) {
        if (err) *err = "tokenizer load: vocab_json and merges_txt are required";
        return false;
    }
    if (!load_vocab_json(cfg.vocab_json, err)) return false;
    if (!load_merges_txt(cfg.merges_txt, err)) return false;

    // Added/special tokens: tokenizer_config.json (the sibling of vocab.json
    // in the owner layout, or cfg.special_tokens when that file is a JSON
    // object of {token: id}); a legacy {"special": {token: id}} file is also
    // accepted.  Another JSON object (e.g. a tokenizer_config.json passed as
    // special_tokens) gets the tokenizer_config parser.
    {
        std::string cfg_path = cfg.special_tokens.empty()
                                   ? dir_of(cfg.vocab_json) + "tokenizer_config.json"
                                   : cfg.special_tokens;
        std::string content;
        if (read_file(cfg_path, content)) {
            bool is_tokcfg = content.find("added_tokens_decoder") != std::string::npos ||
                             content.find("tokenizer_class") != std::string::npos ||
                             content.find("additional_special_tokens") != std::string::npos ||
                             content.find("\"special\"") != std::string::npos;
            if (is_tokcfg) {
                if (!load_tokenizer_config(cfg_path, err)) return false;
            } else {
                if (!cfg.special_tokens.empty() &&
                    !load_special_tokens(cfg.special_tokens, err)) return false;
                // always also try the sibling tokenizer_config.json
                if (!cfg.special_tokens.empty()) {
                    std::string sib = dir_of(cfg.vocab_json) + "tokenizer_config.json";
                    std::string sc;
                    if (sib != cfg_path && read_file(sib, sc)) {
                        if (!load_tokenizer_config(sib, err)) return false;
                    }
                }
            }
        } else if (!cfg.special_tokens.empty()) {
            if (err) *err = "cannot open special tokens json: " + cfg.special_tokens;
            return false;
        }
    }
    // Owner empty-prompt placeholder: pad token = <|endoftext|> (151643).
    empty_fallback_id_ = -1;
    for (const auto& t : added_tokens_)
        if (t.content == "<|endoftext|>") { empty_fallback_id_ = t.id; break; }
    if (empty_fallback_id_ < 0) {
        auto it = vocab_.find("<|endoftext|>");
        if (it != vocab_.end()) empty_fallback_id_ = it->second;
    }
    rebuild_added_index();
    loaded_ = true;
    return true;
}

bool QwenTokenizer::load_vocab_json(const std::string& path, std::string* err) {
    std::string content;
    if (!read_file(path, content)) {
        if (err) *err = "cannot open vocab.json: " + path;
        return false;
    }
    std::unordered_map<std::string, int64_t> parsed;
    if (!parse_json_object_numbers(content, parsed, err)) return false;
    if (parsed.empty()) {
        if (err) *err = "vocab.json is empty: " + path;
        return false;
    }
    vocab_.clear();
    id_to_token_.clear();
    for (const auto& kv : parsed) {
        if (kv.second < 0) {
            if (err) *err = "negative token id in vocab.json: " + kv.first;
            return false;
        }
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
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.find("#version") == 0) continue;
        // each line: "left right"
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string left = line.substr(0, sp);
        std::string right = line.substr(sp + 1);
        while (!right.empty() &&
               std::isspace(static_cast<unsigned char>(right.back())))
            right.pop_back();
        if (left.empty() || right.empty()) continue;
        merges_.emplace_back(left, right);
        // Phase 49: rank key must not collide between ("a b","c") and
        // ("a","b c") -> use a US separator (never present in byte-mapped
        // tokens; a space can occur in a token but '\x1f' occurs in no
        // byte-level BPE token).
        merges_rank_[left + "\x1f" + right] = rank;
        ++rank;
    }
    if (merges_.empty()) {
        // Phase 49: a "no merges" file is legal for tiny synthetic vocabs
        // (the legacy tests use a #version-only merges.txt): BPE then emits
        // the byte-level symbols for every piece.  The vocab must still be
        // the real Qwen vocab for owner parity; a missing/empty file is an
        // error.
        if (err) err->clear();
    }
    return true;
}

// tokenizer_config.json: read added_tokens_decoder (content/id/special/
// lstrip/rstrip), added_tokens, additional_special_tokens, eos_token,
// bos_token, pad_token.  We only walk top-level keys with a tiny scanner.
bool QwenTokenizer::load_tokenizer_config(const std::string& path, std::string* err) {
    std::string s;
    if (!read_file(path, s)) {
        if (err) *err = "cannot open tokenizer_config.json: " + path;
        return false;
    }
    size_t i = 0;
    skip_ws_json(s, i);
    if (i >= s.size() || s[i] != '{') {
        if (err) *err = "tokenizer_config.json: expected '{'";
        return false;
    }
    ++i;
    std::vector<std::pair<std::string, std::string>> decoder_entries;  // id string -> content
    std::vector<std::pair<std::string, std::string>> extra_list;        // "key" -> content
    auto read_string_or_null = [&](std::string& out) -> int {  // 1=string, 0=null, -1=other/err
        skip_ws_json(s, i);
        if (i >= s.size()) return -1;
        if (s[i] == '"') { return parse_json_string(s, i, out) ? 1 : -1; }
        if (s.compare(i, 4, "null") == 0) { i += 4; out.clear(); return 0; }
        return -1;
    };
    while (i < s.size()) {
        skip_ws_json(s, i);
        if (i < s.size() && s[i] == '}') { ++i; break; }
        std::string key;
        if (!parse_json_string(s, i, key)) {
            if (err) *err = "tokenizer_config.json: bad key";
            return false;
        }
        skip_ws_json(s, i);
        if (i >= s.size() || s[i] != ':') {
            if (err) *err = "tokenizer_config.json: expected ':'";
            return false;
        }
        ++i;
        if (key == "added_tokens_decoder") {
            skip_ws_json(s, i);
            if (i >= s.size() || s[i] != '{') {
                if (!skip_json_value(s, i)) { if (err) *err = "bad added_tokens_decoder"; return false; }
            } else {
                ++i;
                while (i < s.size()) {
                    skip_ws_json(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string id_s;
                    if (!parse_json_string(s, i, id_s)) { if (err) *err = "bad id key"; return false; }
                    skip_ws_json(s, i);
                    if (i >= s.size() || s[i] != ':') { if (err) *err = "expected ':' in added_tokens_decoder"; return false; }
                    ++i;
                    skip_ws_json(s, i);
                    if (i >= s.size() || s[i] != '{') {
                        if (!skip_json_value(s, i)) { if (err) *err = "bad added token entry"; return false; }
                        continue;
                    }
                    ++i;
                    std::string content;
                    while (i < s.size()) {
                        skip_ws_json(s, i);
                        if (i < s.size() && s[i] == '}') { ++i; break; }
                        std::string fkey;
                        if (!parse_json_string(s, i, fkey)) { if (err) *err = "bad field key"; return false; }
                        skip_ws_json(s, i);
                        if (i >= s.size() || s[i] != ':') { if (err) *err = "expected ':' in added token"; return false; }
                        ++i;
                        if (fkey == "content") {
                            std::string v;
                            if (read_string_or_null(v) != 1) { if (err) *err = "bad content"; return false; }
                            content = v;
                        } else {
                            if (!skip_json_value(s, i)) { if (err) *err = "bad field value"; return false; }
                        }
                        skip_ws_json(s, i);
                        if (i < s.size() && s[i] == ',') { ++i; continue; }
                    }
                    if (!content.empty()) decoder_entries.emplace_back(id_s, content);
                    skip_ws_json(s, i);
                    if (i < s.size() && s[i] == ',') { ++i; continue; }
                }
            }
            skip_ws_json(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            continue;
        }
        if (key == "additional_special_tokens" || key == "added_tokens" ||
            key == "extra_special_tokens") {
            skip_ws_json(s, i);
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size()) {
                    skip_ws_json(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    std::string v;
                    if (read_string_or_null(v) == 1) extra_list.emplace_back(key, v);
                    skip_ws_json(s, i);
                    if (i < s.size() && s[i] == ',') { ++i; continue; }
                }
            } else {
                if (!skip_json_value(s, i)) { if (err) *err = "bad list"; return false; }
            }
            skip_ws_json(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            continue;
        }
        if (key == "eos_token" || key == "bos_token" || key == "pad_token") {
            std::string v;
            int r = read_string_or_null(v);
            if (r == 1) {
                if (key == "eos_token") eos_id_ = special_tokens_.count(v) ? special_tokens_[v] : -1;
            }
            // resolved later (ids live in added_tokens_decoder)
            if (r == 1) extra_list.emplace_back(std::string("__cfg_") + key, v);
            skip_ws_json(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            continue;
        }
        if (!skip_json_value(s, i)) {
            if (err) *err = "tokenizer_config.json: cannot skip value of key " + key;
            return false;
        }
        skip_ws_json(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
    }

    // Build added tokens: decoder entries first (id from the key), then list
    // entries looked up in the vocab (special tokens are in vocab of the
    // Qwen2.5 files: <|im_start|> etc. live in vocab.json with ids 151643+).
    auto add_added = [&](const std::string& content, int32_t id) {
        if (content.empty() || id < 0) return;
        for (auto& t : added_tokens_) if (t.id == id || t.content == content) return;
        QwenAddedToken t;
        t.content = content;
        t.id = id;
        t.special = true;
        added_tokens_.push_back(t);
    };
    for (const auto& e : decoder_entries) {
        int32_t id = -1;
        try { id = static_cast<int32_t>(std::stol(e.first)); } catch (...) { id = -1; }
        add_added(e.second, id);
    }
    for (const auto& e : extra_list) {
        const std::string& v = e.second;
        int32_t id = -1;
        auto it = vocab_.find(v);
        if (it != vocab_.end()) id = it->second;
        else {
            auto it2 = special_tokens_.find(v);
            if (it2 != special_tokens_.end()) id = it2->second;
        }
        if (id >= 0 && e.first.rfind("__cfg_", 0) == 0) {
            if (e.first == "__cfg_eos_token") eos_id_ = id;
            if (e.first == "__cfg_bos_token") bos_id_ = id;
            continue;  // eos/bos are not additional-special matchers by themselves
        }
        if (id >= 0) add_added(v, id);
    }
    return true;
}

bool QwenTokenizer::load_special_tokens(const std::string& path, std::string* err) {
    std::string content;
    if (!read_file(path, content)) {
        if (err) *err = "cannot open special tokens json: " + path;
        return false;
    }
    std::unordered_map<std::string, int64_t> parsed;
    std::string perr;
    if (!parse_json_object_numbers(content, parsed, &perr)) {
        // Phase 49: the legacy special_tokens file has the nested form
        // {"special": {"<|im_end|>": 151645}} (see tokenizer.py) — read the
        // flattened map by removing one nesting level.
        std::string flat;
        flat.reserve(content.size());
        // strip an outer {"special": { ... }} by finding the first '{' after
        // the nested key and the matching last '}'.
        size_t pos = content.find("\"special\"");
        if (pos == std::string::npos) {
            if (err) *err = "special tokens json: " + perr;
            return false;
        }
        size_t ob = content.find('{', pos);
        if (ob == std::string::npos) { if (err) *err = "special tokens json: bad nested form"; return false; }
        size_t cb = content.find_last_of('}');
        // content[ob+1 .. last '}' before the closing brace of the nested obj]
        size_t end = content.rfind('}', cb == 0 ? 0 : cb - 1);
        flat = "{" + content.substr(ob + 1, end - ob - 1) + "}";
        parsed.clear();
        if (!parse_json_object_numbers(flat, parsed, err)) return false;
    }
    for (const auto& kv : parsed) {
        special_tokens_[kv.first] = static_cast<int32_t>(kv.second);
        bool found = false;
        for (auto& t : added_tokens_)
            if (t.content == kv.first || t.id == kv.second) { found = true; break; }
        if (!found) {
            QwenAddedToken t;
            t.content = kv.first;
            t.id = static_cast<int32_t>(kv.second);
            t.special = true;
            added_tokens_.push_back(t);
        }
    }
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

void QwenTokenizer::rebuild_added_index() {
    added_by_first_.clear();
    // Longest content first, then by id (tie break) per first byte.
    std::vector<int32_t> order(added_tokens_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int32_t>(i);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const auto& x = added_tokens_[static_cast<size_t>(a)];
        const auto& y = added_tokens_[static_cast<size_t>(b)];
        if (x.content.size() != y.content.size()) return x.content.size() > y.content.size();
        return x.id > y.id;
    });
    for (int32_t idx : order) {
        const auto& t = added_tokens_[static_cast<size_t>(idx)];
        if (t.content.empty()) continue;
        added_by_first_[static_cast<unsigned char>(t.content[0])].push_back(idx);
    }
}

// Split `text` into (added-token) | (normal text run) pieces, HF AddedToken
// semantics: literal match, longest content wins, no normalization of the
// matched content.  Returns a flat list of (is_added, token_index, begin,
// end) where begin/end are byte offsets into `text` (end-start may be 0 for
// nothing).
namespace {

struct QwenPiece {
    bool is_added = false;
    int32_t added_idx = -1;
    size_t begin = 0;
    size_t end = 0;
};

std::vector<QwenPiece> split_added(const std::string& text,
                                   const std::vector<QwenAddedToken>& added,
                                   const std::unordered_map<unsigned char, std::vector<int32_t>>& by_first) {
    std::vector<QwenPiece> out;
    size_t run_start = 0;
    size_t i = 0;
    while (i < text.size()) {
        auto it = by_first.find(static_cast<unsigned char>(text[i]));
        if (it == by_first.end()) { ++i; continue; }
        int32_t hit = -1;
        const QwenAddedToken* ht = nullptr;
        for (int32_t idx : it->second) {
            const auto& t = added[static_cast<size_t>(idx)];
            if (text.compare(i, t.content.size(), t.content) == 0) { hit = idx; ht = &t; break; }
        }
        if (hit < 0 || !ht) { ++i; continue; }
        if (i > run_start) {
            QwenPiece p;
            p.is_added = false;
            p.begin = run_start;
            p.end = i;
            out.push_back(p);
        }
        QwenPiece ap;
        ap.is_added = true;
        ap.added_idx = hit;
        ap.begin = i;
        ap.end = i + ht->content.size();
        out.push_back(ap);
        i = ap.end;
        run_start = i;
    }
    if (run_start < text.size()) {
        QwenPiece p;
        p.is_added = false;
        p.begin = run_start;
        p.end = text.size();
        out.push_back(p);
    }
    return out;
}

}  // namespace


// ---------------------------------------------------------------------------
// normalize_nfc
// ---------------------------------------------------------------------------
std::string QwenTokenizer::normalize_nfc(const std::string& text) const {
    if (!nfc_normalize_) return text;
    std::vector<uint32_t> cps = to_codepoints(text);
    if (cps.empty()) return text;
    // 1) canonical decomposition (recursive)
    std::vector<uint32_t> dec;
    dec.reserve(cps.size() * 2);
    for (uint32_t cp : cps) canonical_decompose(cp, dec);
    // 2) canonical ordering: stable sort runs of non-starters by ccc
    for (size_t i = 0; i < dec.size();) {
        size_t j = i;
        while (j < dec.size() && canonical_ccc(dec[j]) != 0) ++j;
        if (j - i > 1) {
            // insertion sort (stable, small runs in practice)
            for (size_t a = i + 1; a < j; ++a) {
                uint32_t v = dec[a];
                uint8_t vc = canonical_ccc(v);
                size_t b = a;
                while (b > i && canonical_ccc(dec[b - 1]) > vc) { dec[b] = dec[b - 1]; --b; }
                dec[b] = v;
            }
        }
        i = j + 1;  // dec[j] is a starter (or end) -> the run ends at j
    }
    // 3) canonical composition (PAIRWISE with blocking rule)
    std::vector<uint32_t> out;
    out.reserve(dec.size());
    size_t starter = 0;
    bool has_starter = false;
    int last_ccc = -1;
    for (size_t i = 0; i < dec.size(); ++i) {
        uint32_t ch = dec[i];
        uint8_t cc = canonical_ccc(ch);
        bool composed = false;
        if (has_starter) {
            // A non-starter can be combined with the last starter only if no
            // intervening character has ccc >= its own (blocking rule).
            // last_ccc: ccc of the last character that did not compose.
            if (last_ccc < 0 || last_ccc < static_cast<int>(cc) || cc == 0) {
                uint32_t comp = 0;
                if (canonical_compose_pair(out[starter], ch, comp)) {
                    out[starter] = comp;
                    composed = true;
                }
            }
        }
        if (!composed) {
            if (cc == 0) { starter = out.size(); has_starter = true; last_ccc = -1; }
            else if (last_ccc < 0 || static_cast<int>(cc) > last_ccc) last_ccc = cc;
            out.push_back(ch);
        }
    }
    return from_codepoints(out);
}

// ---------------------------------------------------------------------------
// pre_tokenize: returns [begin,end) byte spans of the NFC text pieces.
// ---------------------------------------------------------------------------
void QwenTokenizer::pre_tokenize(const std::string& norm,
                                 std::vector<std::pair<size_t, size_t>>& spans) const {
    spans.clear();
    if (norm.empty()) return;
    // byte offset of each code point (for mapping match positions back to
    // byte offsets of the NFC string).
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    cps.reserve(norm.size());
    for (size_t pos = 0; pos < norm.size();) {
        uint32_t cp = 0;
        size_t n = utf8_decode(norm, pos, cp);
        cps.push_back(cp);
        offs.push_back(pos);
        pos = n;
    }
    offs.push_back(norm.size());
    size_t i = 0;
    const size_t n = cps.size();
    while (i < n) {
        size_t m = qwen_regex_match_at(cps, i);
        if (m == 0) {
            // Unmatched run: find the next match start (or end).
            size_t j = i + 1;
            while (j < n && qwen_regex_match_at(cps, j) == 0) ++j;
            spans.emplace_back(offs[i], offs[j]);
            i = j;
        } else {
            spans.emplace_back(offs[i], offs[i + m]);
            i += m;
        }
    }
}

// ---------------------------------------------------------------------------
// BPE: one pre-token piece -> ids.  Mirrors tokenizers BPE:
//   symbols = bytes of the piece mapped through bytes_to_unicode (each as a
//   vocab id); repeatedly merge the pair with the lowest merge rank (ties:
//   leftmost); lookup the merged token id in the vocab; if the merged
//   token is not in the vocab the pair is not merged (tokenizers skips the
//   pair).
// ---------------------------------------------------------------------------
void QwenTokenizer::bpe_segment(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    std::vector<int32_t> ids;
    ids.reserve(piece.size());
    for (unsigned char c : piece) {
        const std::string& ch = bm_.bs[c];
        auto it = vocab_.find(ch);
        if (it == vocab_.end()) {
            // Fail-closed would be an error; the Qwen vocab covers all 256
            // byte-map chars.  As a total function: pass a negative id so
            // callers can detect it (should never happen on a valid vocab).
            out.push_back(-1 - static_cast<int32_t>(c));
            continue;
        }
        ids.push_back(it->second);
    }
    // Repeatedly apply the lowest-rank adjacent merge (tokenizers semantics).
    while (ids.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = ids.size();
        int32_t best_new = -1;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const std::string& a = id_to_token_[static_cast<size_t>(ids[i])];
            const std::string& b = id_to_token_[static_cast<size_t>(ids[i + 1])];
            auto rit = merges_rank_.find(a + "\x1f" + b);
            if (rit == merges_rank_.end()) continue;
            if (rit->second >= best_rank) continue;
            auto vit = vocab_.find(a + b);
            if (vit == vocab_.end()) continue;   // merged string not in vocab: no merge
            best_rank = rit->second;
            best_idx = i;
            best_new = vit->second;
        }
        if (best_idx == ids.size()) break;
        // Replace the pair at best_idx with the merged id; the merged token
        // may merge again with its new neighbours in a later round.
        ids[best_idx] = best_new;
        ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_idx) + 1);
    }
    for (int32_t id : ids) out.push_back(id);
}

bool QwenTokenizer::encode_with_options(const std::string& text,
                                        std::vector<int32_t>& token_ids,
                                        std::string* err,
                                        bool skip_special) const {
    if (!loaded_) {
        if (err) *err = "tokenizer not loaded";
        return false;
    }
    (void)err;
    token_ids.clear();
    if (text.empty()) {
        // owner tokenizer behavior (MiniMaxH3Tokenizer.tokenize_with_weights):
        // an empty (or all-added-token) prompt yields the pad placeholder
        // [151643] so the text encoder always receives >= 1 token.
        if (empty_fallback_id_ >= 0) token_ids.push_back(empty_fallback_id_);
        return true;
    }
    // 1) added-token split (literal, on the ORIGINAL text)
    std::vector<QwenPiece> pieces = split_added(text, added_tokens_, added_by_first_);
    for (const auto& p : pieces) {
        if (p.is_added) {
            const auto& t = added_tokens_[static_cast<size_t>(p.added_idx)];
            if (!skip_special) token_ids.push_back(t.id);
            continue;
        }
        // 2) NFC + pre-tokenize + BPE on the plain run
        std::string run = text.substr(p.begin, p.end - p.begin);
        std::string norm = normalize_nfc(run);
        std::vector<std::pair<size_t, size_t>> spans;
        pre_tokenize(norm, spans);
        for (const auto& sp : spans) bpe_segment(norm.substr(sp.first, sp.second - sp.first), token_ids);
    }
    return true;
}

bool QwenTokenizer::encode(const std::string& text,
                           std::vector<int32_t>& token_ids,
                           std::string* err) const {
    token_ids.clear();
    if (!encode_with_options(text, token_ids, err, /*skip_special*/ false)) return false;
    if (add_special_tokens_) {
        int32_t bos = bos_id_;
        int32_t eos = eos_id_;
        auto lookup = [&](const char* tok) -> int32_t {
            auto it = special_tokens_.find(tok);
            if (it != special_tokens_.end()) return it->second;
            auto it2 = vocab_.find(tok);
            return it2 != vocab_.end() ? it2->second : -1;
        };
        if (bos < 0) bos = lookup("<|im_start|>");
        if (eos < 0) eos = lookup("<|im_end|>");
        if (bos >= 0) token_ids.insert(token_ids.begin(), bos);
        if (eos >= 0) token_ids.push_back(eos);
    }
    return true;
}

bool QwenTokenizer::encode_add_special(const std::string& text,
                                       std::vector<int32_t>& token_ids,
                                       std::string* err) const {
    token_ids.clear();
    if (!encode_with_options(text, token_ids, err, /*skip_special*/ false)) return false;
    if (bos_id_ >= 0) token_ids.insert(token_ids.begin(), bos_id_);
    if (eos_id_ >= 0) token_ids.push_back(eos_id_);
    return true;
}

bool QwenTokenizer::encode_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    std::vector<int32_t>& token_ids,
    std::string* err,
    bool add_generation_prompt) const {
    // Vanilla Qwen2.5 ChatML template:
    //   {%- if messages[0]['role'] == 'system' %}<|im_start|>system\n{content}<|im_end|>\n
    //   {%- else %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    //   {%- for m in messages %}<|im_start|>{role}\n{content}<|im_end|>\n
    //   {%- if add_generation_prompt %}<|im_start|>assistant\n
    if (!loaded_) {
        if (err) *err = "tokenizer not loaded";
        return false;
    }
    std::string chatml;
    if (messages.empty() || messages[0].first != "system") {
        chatml += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    }
    for (const auto& m : messages) {
        chatml += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
    }
    if (add_generation_prompt) chatml += "<|im_start|>assistant\n";
    return encode(chatml, token_ids, err);
}

bool QwenTokenizer::token_id(const std::string& tok, int32_t& out) const {
    for (const auto& t : added_tokens_) {
        if (t.content == tok) { out = t.id; return true; }
    }
    auto it = vocab_.find(tok);
    if (it == vocab_.end()) return false;
    out = it->second;
    return true;
}

bool QwenTokenizer::decode(const std::vector<int32_t>& token_ids,
                           std::string& text,
                           std::string* err) const {
    return decode_with_options(token_ids, text, err, /*skip_special*/ false);
}

bool QwenTokenizer::decode_with_options(const std::vector<int32_t>& token_ids,
                                        std::string& text,
                                        std::string* err,
                                        bool skip_special) const {
    text.clear();
    std::unordered_map<int32_t, std::string> added_content;
    std::unordered_map<int32_t, bool> added_special;
    for (const auto& t : added_tokens_) {
        added_content[t.id] = t.content;
        added_special[t.id] = t.special;
    }
    std::string raw;
    for (int32_t id : token_ids) {
        if (id < 0) {
            if (err) *err = "negative token id: " + std::to_string(id);
            return false;
        }
        const bool in_vocab = static_cast<size_t>(id) < id_to_token_.size() &&
                              !id_to_token_[static_cast<size_t>(id)].empty();
        // Added tokens (special or not) decode to their literal content.
        auto ait = added_content.find(id);
        if (ait != added_content.end()) {
            if (skip_special && added_special[id]) continue;
            raw += ait->second;
            continue;
        }
        if (!in_vocab) {
            if (err) *err = "token id out of range: " + std::to_string(id);
            return false;
        }
        const std::string& tok = id_to_token_[static_cast<size_t>(id)];
        // Byte-level decoder: each mapped char in the token string is one
        // byte (the token may be a merge of several byte-map chars).
        // Byte-level decode: the token string is a concatenation of
        // byte-map characters (each 1..3 UTF-8 bytes).  Map every byte-map
        // character back to its byte (the inverse map is by UTF-8 char).
        std::string decoded;
        bool all_mapped = true;
        for (size_t k = 0; k < tok.size();) {
            const unsigned char c0 = static_cast<unsigned char>(tok[k]);
            size_t len = (c0 < 0x80) ? 1 : ((c0 & 0xE0) == 0xC0 ? 2 : ((c0 & 0xF0) == 0xE0 ? 3 : 4));
            if (k + len > tok.size()) { all_mapped = false; break; }
            auto bit = bm_.to_byte.find(tok.substr(k, len));
            if (bit == bm_.to_byte.end()) { all_mapped = false; break; }
            decoded.push_back(static_cast<char>(bit->second));
            k += len;
        }
        raw += all_mapped ? decoded : tok;   // non-byte-mapped token: literal
    }
    text = raw;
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
