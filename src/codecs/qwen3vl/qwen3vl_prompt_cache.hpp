#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace r9700::codecs::qwen3vl {

struct PromptCacheKeyInput {
    std::string model_path;
    std::string prompt;
    std::vector<std::string> ref_paths;
    std::vector<uint8_t> ref_kinds;
    std::string extra_tag;
    int32_t max_frames = 16;
};

struct CachedPromptEmbedding {
    std::string cache_key_hex;
    int32_t seq_len = 0;
    int32_t hidden_size = 0;
    std::vector<uint16_t> text_embeds_bf16; // [seq_len * hidden_size] raw BF16 bits
    std::vector<int32_t> token_tags;        // [seq_len]

    size_t payload_bytes() const noexcept {
        return text_embeds_bf16.size() * sizeof(uint16_t) +
               token_tags.size() * sizeof(int32_t);
    }
};

struct PromptCacheStats {
    uint64_t mem_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t misses = 0;
    uint64_t puts = 0;
    size_t mem_entries = 0;
    size_t mem_bytes = 0;
};

class Qwen3VLPromptCache {
public:
    explicit Qwen3VLPromptCache(
        std::string cache_dir,
        size_t max_mem_entries = 16,
        size_t max_mem_bytes = 256ULL << 20);

    Qwen3VLPromptCache(const Qwen3VLPromptCache&) = delete;
    Qwen3VLPromptCache& operator=(const Qwen3VLPromptCache&) = delete;

    static std::string sha256_hex(const void* data, size_t nbytes);
    static std::string sha256_hex(std::string_view sv);
    static bool is_rejected_quant_path(std::string_view path);
    static bool validate_lossless_quant_tag(std::string_view tag, std::string* err = nullptr);

    static bool compute_cache_key(
        const PromptCacheKeyInput& in,
        std::string& out_hex,
        std::string* err = nullptr);

    bool get(
        const std::string& key_hex,
        CachedPromptEmbedding& out,
        std::string* err = nullptr);

    bool put(
        const CachedPromptEmbedding& entry,
        std::string* err = nullptr);

    PromptCacheStats stats() const;
    void clear_memory();

    const std::string& cache_dir() const noexcept { return cache_dir_; }

private:
    using LruList = std::list<CachedPromptEmbedding>;

    void upsert_lru_locked(CachedPromptEmbedding entry);
    std::string entry_path(const std::string& key_hex) const;

    std::string cache_dir_;
    size_t max_mem_entries_ = 16;
    size_t max_mem_bytes_ = 256ULL << 20;

    mutable std::mutex mu_;
    LruList lru_;
    std::unordered_map<std::string, LruList::iterator> index_;
    size_t mem_bytes_ = 0;
    uint64_t mem_hits_ = 0;
    uint64_t disk_hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t puts_ = 0;
};

} // namespace r9700::codecs::qwen3vl
