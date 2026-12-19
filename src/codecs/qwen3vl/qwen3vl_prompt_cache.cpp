#include "codecs/qwen3vl/qwen3vl_prompt_cache.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

namespace r9700::codecs::qwen3vl {
namespace {
constexpr const char* kCacheFormat = "r9700.qwen3vl.prompt_cache.v1";
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
};

class Sha256 {
public:
    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take; p += take; len -= take;
            if (buf_len_ == 64) { compress(buf_); buf_len_ = 0; }
        }
    }
    void update_u64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
        update(b, 8);
    }
    void update_str(std::string_view sv) {
        update_u64(sv.size());
        if (!sv.empty()) update(sv.data(), sv.size());
    }
    std::array<uint8_t, 32> digest() {
        const uint64_t bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) { std::memset(buf_ + buf_len_, 0, 64 - buf_len_); compress(buf_); buf_len_ = 0; }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<uint8_t>((bits >> ((7 - i) * 8)) & 0xffu);
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[i * 4 + j] = static_cast<uint8_t>((h_[i] >> ((3 - j) * 8)) & 0xffu);
        return out;
    }
    static std::string to_hex(const std::array<uint8_t, 32>& d) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) { s[i * 2] = kHex[(d[i] >> 4) & 0x0fu]; s[i * 2 + 1] = kHex[d[i] & 0x0fu]; }
        return s;
    }

private:
    void compress(const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                                ((e & f) ^ ((~e) & g)) + kSha256K[i] + w[i];
            const uint32_t t2 = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
                                ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
    uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

bool normalize_key_hex(std::string_view key, std::string& out_lower) {
    if (key.size() != 64) return false;
    out_lower.resize(64);
    for (size_t i = 0; i < 64; ++i) {
        const auto c = static_cast<unsigned char>(key[i]);
        if (!std::isxdigit(c)) return false;
        out_lower[i] = static_cast<char>(std::tolower(c));
    }
    return true;
}

bool hash_file_contents(const std::string& path, std::array<uint8_t, 32>& out_digest) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    Sha256 h;
    std::array<char, 65536> buf{};
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        if (const auto got = ifs.gcount(); got > 0) h.update(buf.data(), static_cast<size_t>(got));
    }
    if (ifs.bad()) return false;
    out_digest = h.digest();
    return true;
}

void update_stat_fp(Sha256& h, const struct stat& st) {
    h.update_u64(static_cast<uint64_t>(st.st_size));
    h.update_u64(static_cast<uint64_t>(st.st_mtim.tv_sec));
    h.update_u64(static_cast<uint64_t>(st.st_mtim.tv_nsec));
}

} // namespace

Qwen3VLPromptCache::Qwen3VLPromptCache(std::string cache_dir, size_t max_mem_entries, size_t max_mem_bytes)
    : cache_dir_(std::move(cache_dir)), max_mem_entries_(max_mem_entries), max_mem_bytes_(max_mem_bytes) {}

std::string Qwen3VLPromptCache::sha256_hex(const void* data, size_t nbytes) {
    Sha256 h;
    if (nbytes > 0) h.update(data, nbytes);
    return Sha256::to_hex(h.digest());
}

std::string Qwen3VLPromptCache::sha256_hex(std::string_view sv) { return sha256_hex(sv.data(), sv.size()); }

bool Qwen3VLPromptCache::validate_lossless_quant_tag(std::string_view tag, std::string* err) {
    std::string lower(tag.size(), '\0');
    for (size_t i = 0; i < tag.size(); ++i) {
        lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tag[i])));
    }
    constexpr std::string_view kForbidden[] = {
        "int4", "uint4", "w4a8", "w4a4", "w4a16",
        "fp4", "nf4", "nvfp4", "mxfp4", "4bit", "4-bit", "awq", "gptq"
    };
    for (std::string_view bad : kForbidden) {
        if (lower.find(bad) != std::string::npos) {
            if (err) {
                *err = "Qwen3VLPromptCache: sub-8-bit quantization tag '" + std::string(bad) +
                       "' is strictly forbidden";
            }
            return false;
        }
    }
    return true;
}

bool Qwen3VLPromptCache::is_rejected_quant_path(std::string_view path) {
    return !validate_lossless_quant_tag(path, nullptr);
}

bool Qwen3VLPromptCache::compute_cache_key(
    const PromptCacheKeyInput& in, std::string& out_hex, std::string* err) {
    if (!validate_lossless_quant_tag(in.model_path, err) ||
        !validate_lossless_quant_tag(in.extra_tag, err)) {
        return false;
    }
    if (!in.ref_kinds.empty() && in.ref_kinds.size() != in.ref_paths.size()) {
        if (err) *err = "Qwen3VLPromptCache: ref_kinds size mismatch with ref_paths";
        return false;
    }
    Sha256 master;
    master.update_str(kCacheFormat);
    master.update_str(in.model_path);

    struct stat mst{};
    if (!in.model_path.empty() && ::stat(in.model_path.c_str(), &mst) == 0) {
        if (S_ISREG(mst.st_mode)) {
            const uint8_t tag = 1;
            master.update(&tag, 1);
            update_stat_fp(master, mst);
        } else if (S_ISDIR(mst.st_mode)) {
            const uint8_t tag = 2;
            master.update(&tag, 1);
            std::vector<std::string> names;
            std::error_code ec;
            for (const auto& de : std::filesystem::directory_iterator(in.model_path, ec)) {
                const std::string fn = de.path().filename().string();
                if (is_rejected_quant_path(fn)) {
                    if (err) *err = "Qwen3VLPromptCache: forbidden INT4/AWQ/GPTQ shard in model dir";
                    return false;
                }
                if (de.is_regular_file(ec)) names.push_back(fn);
            }
            std::sort(names.begin(), names.end());
            master.update_u64(names.size());
            for (const auto& fn : names) {
                struct stat fst{};
                master.update_str(fn);
                if (::stat((in.model_path + "/" + fn).c_str(), &fst) == 0) update_stat_fp(master, fst);
            }
        }
    } else {
        const uint8_t tag = 0;
        master.update(&tag, 1);
    }

    master.update_str(in.prompt);
    master.update_str(in.extra_tag);
    master.update_u64(static_cast<uint64_t>(static_cast<uint32_t>(in.max_frames)));
    master.update_u64(in.ref_paths.size());
    for (size_t i = 0; i < in.ref_paths.size(); ++i) {
        struct stat rst{};
        std::array<uint8_t, 32> file_sha{};
        if (in.ref_paths[i].empty() || ::stat(in.ref_paths[i].c_str(), &rst) != 0 ||
            !S_ISREG(rst.st_mode) || !hash_file_contents(in.ref_paths[i], file_sha)) {
            if (err) *err = "Qwen3VLPromptCache: missing or unreadable ref_path: " + in.ref_paths[i];
            return false;
        }
        const uint8_t kind = (i < in.ref_kinds.size()) ? in.ref_kinds[i] : 0u;
        master.update_u64(i);
        master.update(&kind, 1);
        master.update_str(in.ref_paths[i]);
        update_stat_fp(master, rst);
        master.update(file_sha.data(), file_sha.size());
    }
    out_hex = Sha256::to_hex(master.digest());
    return true;
}

std::string Qwen3VLPromptCache::entry_path(const std::string& key_hex) const {
    return cache_dir_ + "/" + key_hex + ".safetensors";
}

void Qwen3VLPromptCache::upsert_lru_locked(CachedPromptEmbedding entry) {
    const std::string key = entry.cache_key_hex;
    if (auto it = index_.find(key); it != index_.end()) {
        mem_bytes_ -= it->second->payload_bytes();
        lru_.erase(it->second);
        index_.erase(it);
    }
    const size_t bytes = entry.payload_bytes();
    if (max_mem_entries_ == 0 || bytes > max_mem_bytes_) return;
    while (!lru_.empty() && (lru_.size() + 1 > max_mem_entries_ || mem_bytes_ + bytes > max_mem_bytes_)) {
        mem_bytes_ -= lru_.back().payload_bytes();
        index_.erase(lru_.back().cache_key_hex);
        lru_.pop_back();
    }
    lru_.push_front(std::move(entry));
    index_[key] = lru_.begin();
    mem_bytes_ += bytes;
}

bool Qwen3VLPromptCache::get(const std::string& key_hex, CachedPromptEmbedding& out, std::string* err) {
    std::string norm_key;
    if (!normalize_key_hex(key_hex, norm_key)) {
        if (err) *err = "Qwen3VLPromptCache::get: invalid 64-hex cache key";
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = index_.find(norm_key); it != index_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        out = *(it->second);
        ++mem_hits_;
        return true;
    }
    const std::string path = entry_path(norm_key);
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) { ++misses_; return false; }
    auto fail_corrupt = [&](const char* msg) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (err) *err = std::string("Qwen3VLPromptCache::get: ") + msg;
        ++misses_;
        return false;
    };
    if (!S_ISREG(st.st_mode) || st.st_size < 16) return fail_corrupt("truncated cache file");

    uint64_t hdr_len = 0;
    {
        std::ifstream ifs(path, std::ios::binary);
        uint8_t hdr_buf[8]{};
        if (!ifs.read(reinterpret_cast<char*>(hdr_buf), 8)) return fail_corrupt("short header");
        for (int i = 0; i < 8; ++i) hdr_len |= (uint64_t(hdr_buf[i]) << (i * 8));
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (hdr_len == 0 || hdr_len > (16ULL << 20) || 8ULL + hdr_len > file_size)
        return fail_corrupt("corrupt header length");

    SafetensorsMmap mmap;
    std::string mmap_err;
    if (!mmap.open(path, &mmap_err)) return fail_corrupt(mmap_err.c_str());
    const auto& meta = mmap.metadata();
    if (!meta.contains("cache_key") || meta.at("cache_key") != norm_key ||
        !meta.contains("format") || meta.at("format") != kCacheFormat ||
        !mmap.has("text_embeds") || !mmap.has("text_token_tags"))
        return fail_corrupt("schema or cache_key metadata mismatch");

    const auto& te = mmap.at("text_embeds");
    const auto& tt = mmap.at("text_token_tags");
    if (te.dtype != DType::BF16 || te.shape.size() != 2 || te.shape[0] <= 0 || te.shape[1] <= 0 ||
        tt.dtype != DType::I32 || tt.shape.size() != 1 || tt.shape[0] != te.shape[0])
        return fail_corrupt("unexpected tensor dtype or shape");

    const size_t seq_len = static_cast<size_t>(te.shape[0]), hidden = static_cast<size_t>(te.shape[1]);
    const size_t te_bytes = seq_len * hidden * sizeof(uint16_t), tt_bytes = seq_len * sizeof(int32_t);
    const uint64_t data_base = 8ULL + hdr_len;
    if (te.nbytes() != te_bytes || tt.nbytes() != tt_bytes || te.host_ptr == nullptr || tt.host_ptr == nullptr ||
        te.data_offset_end < te.data_offset_begin || tt.data_offset_end < tt.data_offset_begin ||
        data_base + te.data_offset_end > file_size || data_base + tt.data_offset_end > file_size)
        return fail_corrupt("truncated tensor payload");

    CachedPromptEmbedding loaded{norm_key, static_cast<int32_t>(seq_len), static_cast<int32_t>(hidden),
                                 std::vector<uint16_t>(seq_len * hidden), std::vector<int32_t>(seq_len)};
    std::memcpy(loaded.text_embeds_bf16.data(), te.host_ptr, te_bytes);
    std::memcpy(loaded.token_tags.data(), tt.host_ptr, tt_bytes);
    out = loaded;
    upsert_lru_locked(std::move(loaded));
    ++disk_hits_;
    return true;
}

bool Qwen3VLPromptCache::put(const CachedPromptEmbedding& entry, std::string* err) {
    std::string norm_key;
    if (!normalize_key_hex(entry.cache_key_hex, norm_key)) {
        if (err) *err = "Qwen3VLPromptCache::put: invalid 64-hex cache_key_hex";
        return false;
    }
    if (entry.seq_len <= 0 || entry.hidden_size <= 0 ||
        entry.text_embeds_bf16.size() != static_cast<size_t>(entry.seq_len) * static_cast<size_t>(entry.hidden_size) ||
        entry.token_tags.size() != static_cast<size_t>(entry.seq_len)) {
        if (err) *err = "Qwen3VLPromptCache::put: invalid dimensions or element count";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    if (ec) { if (err) *err = "Qwen3VLPromptCache::put: create_directories failed: " + ec.message(); return false; }
    static std::atomic<uint64_t> tmp_seq{0};
    const std::string final_path = entry_path(norm_key);
    const std::string tmp_path = cache_dir_ + "/.tmp_" + norm_key + "_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed)) + ".safetensors";
    SafetensorsWriter writer;
    writer.add_metadata("format", kCacheFormat);
    writer.add_metadata("cache_key", norm_key);
    writer.add_metadata("seq_len", std::to_string(entry.seq_len));
    writer.add_metadata("hidden_size", std::to_string(entry.hidden_size));
    if (!writer.add_tensor("text_embeds", DType::BF16, {entry.seq_len, entry.hidden_size}, entry.text_embeds_bf16.data(), false, err) ||
        !writer.add_tensor("text_token_tags", DType::I32, {entry.seq_len}, entry.token_tags.data(), false, err) ||
        !writer.write_to_file(tmp_path, err)) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::filesystem::remove(tmp_path, ec);
        if (err) *err = "Qwen3VLPromptCache::put: atomic rename failed";
        return false;
    }
    CachedPromptEmbedding stored = entry;
    stored.cache_key_hex = norm_key;
    upsert_lru_locked(std::move(stored));
    ++puts_;
    return true;
}

PromptCacheStats Qwen3VLPromptCache::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {mem_hits_, disk_hits_, misses_, puts_, lru_.size(), mem_bytes_};
}

void Qwen3VLPromptCache::clear_memory() {
    std::lock_guard<std::mutex> lock(mu_);
    lru_.clear(); index_.clear(); mem_bytes_ = 0;
}

} // namespace r9700::codecs::qwen3vl
