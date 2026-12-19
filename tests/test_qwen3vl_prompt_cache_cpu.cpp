#include "r9700/paths.hpp"
#include "codecs/qwen3vl/qwen3vl_prompt_cache.hpp"
#include "r9700/safetensors.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace r9700;
using namespace r9700::codecs::qwen3vl;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "[FAIL] " << __LINE__ << ": " << (msg) << std::endl;   \
            return 1;                                                           \
        }                                                                       \
    } while (0)

namespace {

void write_bytes(const std::string& path, const std::string& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
}

CachedPromptEmbedding make_synthetic(const std::string& key, int32_t seq, int32_t hid, uint16_t seed) {
    CachedPromptEmbedding e;
    e.cache_key_hex = key;
    e.seq_len = seq;
    e.hidden_size = hid;
    e.text_embeds_bf16.resize(static_cast<size_t>(seq) * static_cast<size_t>(hid));
    e.token_tags.resize(static_cast<size_t>(seq));
    for (size_t i = 0; i < e.text_embeds_bf16.size(); ++i) {
        e.text_embeds_bf16[i] = static_cast<uint16_t>((i * 131u + seed) & 0xffffu);
    }
    for (int32_t i = 0; i < seq; ++i) e.token_tags[static_cast<size_t>(i)] = (i % 3 == 0) ? 0 : 1;
    return e;
}

} // namespace

int main() {
    const std::string scratch_root = (r9700::default_scratch_dir().string() + "/qwen_prompt_cache_ut");
    std::error_code ec;
    std::filesystem::remove_all(scratch_root, ec);
    std::filesystem::create_directories(scratch_root, ec);

    // 1. SHA-256 standard vectors & key sensitivity + INT4/AWQ/GPTQ rejection
    CHECK(Qwen3VLPromptCache::sha256_hex("") ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256('') mismatch");
    CHECK(Qwen3VLPromptCache::sha256_hex("abc") ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256('abc') mismatch");

    const std::string ref_a = scratch_root + "/ref_a.bin";
    const std::string ref_b = scratch_root + "/ref_b.bin";
    const std::string fake_model = scratch_root + "/qwen3vl_bf16.safetensors";
    write_bytes(ref_a, "IMAGE_BYTES_ALPHA_001");
    write_bytes(ref_b, "IMAGE_BYTES_BETA_002");
    write_bytes(fake_model, "MODEL_HEADER_STUB");

    PromptCacheKeyInput kin;
    kin.model_path = fake_model;
    kin.prompt = "A cinematic rainy neon street at midnight";
    kin.ref_paths = {ref_a, ref_b};
    kin.ref_kinds = {0, 2};
    kin.extra_tag = "h3_544p";

    std::string k0, k0_dup, k_prompt, k_order, k_img, k_model, err;
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin, k0, &err) && k0.size() == 64, "k0 compute failed");
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin, k0_dup) && k0 == k0_dup, "k0 determinism failed");

    PromptCacheKeyInput kin_p = kin;
    kin_p.prompt.back() = '!';
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin_p, k_prompt) && k_prompt != k0, "1-char prompt diff");

    PromptCacheKeyInput kin_ord = kin;
    std::swap(kin_ord.ref_paths[0], kin_ord.ref_paths[1]);
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin_ord, k_order) && k_order != k0, "ref order diff");

    write_bytes(ref_a, "IMAGE_BYTES_ALPHA_002"); // same path & length, 1-byte content diff
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin, k_img) && k_img != k0, "same-path ref content diff");

    PromptCacheKeyInput kin_m = kin;
    kin_m.model_path = scratch_root + "/qwen3vl_fp8.safetensors";
    CHECK(Qwen3VLPromptCache::compute_cache_key(kin_m, k_model) && k_model != k_img, "model_path diff");

    for (const char* bad : {"/models/Qwen3-VL-INT4.safetensors", "qwen_awq_4bit", "/tmp/model-GPTQ"}) {
        PromptCacheKeyInput bad_in = kin;
        bad_in.model_path = bad;
        std::string out_bad;
        CHECK(!Qwen3VLPromptCache::compute_cache_key(bad_in, out_bad, &err), "failed to reject INT4/AWQ/GPTQ");
    }
    PromptCacheKeyInput missing_ref = kin;
    missing_ref.ref_paths.push_back(scratch_root + "/nonexistent.png");
    missing_ref.ref_kinds.push_back(0);
    CHECK(!Qwen3VLPromptCache::compute_cache_key(missing_ref, k_model, &err), "failed to reject missing ref");
    std::cout << "[PASS] SHA-256 vectors, key sensitivity, and INT4/AWQ/GPTQ rejection\n";

    // 2. Real H3 tensor roundtrip & latency benchmark (~24 MiB [2355, 5120] BF16 + [2355] I32)
    const std::string cond_path = "build/cond_544p_s20261215.safetensors";
    SafetensorsMmap cond_mmap;
    CHECK(cond_mmap.open(cond_path, &err), "open cond_544p failed: " + err);
    CHECK(cond_mmap.has("text_embeds") && cond_mmap.has("text_token_tags"), "missing text_embeds/tags");
    const auto& te = cond_mmap.at("text_embeds");
    const auto& tt = cond_mmap.at("text_token_tags");
    CHECK(te.dtype == DType::BF16 && tt.dtype == DType::I32, "unexpected cond dtype");
    const int32_t real_seq = static_cast<int32_t>(te.shape.size() == 3 ? te.shape[1] : te.shape[0]);
    const int32_t real_hid = static_cast<int32_t>(te.shape.back());

    CachedPromptEmbedding real_entry;
    real_entry.cache_key_hex = k0;
    real_entry.seq_len = real_seq;
    real_entry.hidden_size = real_hid;
    real_entry.text_embeds_bf16.resize(static_cast<size_t>(real_seq) * static_cast<size_t>(real_hid));
    real_entry.token_tags.resize(static_cast<size_t>(real_seq));
    std::memcpy(real_entry.text_embeds_bf16.data(), te.host_ptr, te.nbytes());
    std::memcpy(real_entry.token_tags.data(), tt.host_ptr, tt.nbytes());

    const std::string cache_dir = scratch_root + "/cache_store";
    Qwen3VLPromptCache cache(cache_dir, /*max_mem_entries=*/16, /*max_mem_bytes=*/256ULL << 20);
    CHECK(cache.put(real_entry, &err), "put real H3 entry failed: " + err);
    cache.clear_memory();
    CHECK(cache.stats().mem_entries == 0 && cache.stats().mem_bytes == 0, "clear_memory failed");

    CachedPromptEmbedding disk_out;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(cache.get(k0, disk_out, &err), "disk get failed: " + err);
    const auto t1 = std::chrono::steady_clock::now();
    const double disk_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(disk_out.seq_len == real_seq && disk_out.hidden_size == real_hid, "disk shape mismatch");
    CHECK(std::memcmp(disk_out.text_embeds_bf16.data(), real_entry.text_embeds_bf16.data(), te.nbytes()) == 0,
          "disk text_embeds_bf16 memcmp != 0");
    CHECK(std::memcmp(disk_out.token_tags.data(), real_entry.token_tags.data(), tt.nbytes()) == 0,
          "disk token_tags memcmp != 0");
    CHECK(disk_ms < 100.0, "disk get exceeded 100 ms");

    CachedPromptEmbedding mem_out;
    const auto t2 = std::chrono::steady_clock::now();
    CHECK(cache.get(k0, mem_out, &err), "mem get failed: " + err);
    const auto t3 = std::chrono::steady_clock::now();
    const double mem_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    CHECK(std::memcmp(mem_out.text_embeds_bf16.data(), real_entry.text_embeds_bf16.data(), te.nbytes()) == 0,
          "mem text_embeds_bf16 memcmp != 0");
    CHECK(std::memcmp(mem_out.token_tags.data(), real_entry.token_tags.data(), tt.nbytes()) == 0,
          "mem token_tags memcmp != 0");
    CHECK(mem_ms < 20.0, "mem get exceeded 20 ms");
    std::cout << "[PASS] Real H3 [" << real_seq << ", " << real_hid << "] BF16 roundtrip: "
              << "disk_get=" << disk_ms << " ms (<100 ms), mem_get=" << mem_ms << " ms (<20 ms)\n";

    // 3. LRU capacity eviction (entries & bytes) + disk fallback
    const std::string lru_dir = scratch_root + "/lru_store";
    const std::string k1 = Qwen3VLPromptCache::sha256_hex("entry_1");
    const std::string k2 = Qwen3VLPromptCache::sha256_hex("entry_2");
    const std::string k3 = Qwen3VLPromptCache::sha256_hex("entry_3");
    auto e1 = make_synthetic(k1, 64, 1024, 11); // ~128 KiB
    auto e2 = make_synthetic(k2, 64, 1024, 22);
    auto e3 = make_synthetic(k3, 64, 1024, 33);
    Qwen3VLPromptCache lru_cache(lru_dir, /*max_mem_entries=*/2, /*max_mem_bytes=*/e1.payload_bytes() * 2 + 64);
    CHECK(lru_cache.put(e1) && lru_cache.put(e2), "lru put e1/e2");
    CachedPromptEmbedding tmp;
    CHECK(lru_cache.get(k1, tmp), "touch k1 to make k2 oldest");
    CHECK(lru_cache.put(e3), "lru put e3 evicts k2");
    CHECK(lru_cache.stats().mem_entries == 2, "lru mem_entries != 2");
    CHECK(lru_cache.get(k1, tmp) && lru_cache.stats().mem_hits == 2, "k1 should stay in RAM");
    const uint64_t prev_disk = lru_cache.stats().disk_hits;
    CHECK(lru_cache.get(k2, tmp) && lru_cache.stats().disk_hits == prev_disk + 1, "k2 should hit disk");

    const std::string byte_dir = scratch_root + "/byte_store";
    Qwen3VLPromptCache byte_cache(byte_dir, /*max_mem_entries=*/16, /*max_mem_bytes=*/e1.payload_bytes() + 32);
    CHECK(byte_cache.put(e1) && byte_cache.put(e2), "byte_cache put");
    CHECK(byte_cache.stats().mem_entries == 1, "byte_cache max_mem_bytes eviction failed");
    std::cout << "[PASS] Bounded LRU eviction (entries & bytes) with disk fallback\n";

    // 4. Corrupt/truncated recovery + dynamic hidden_size=6144 (H3.1+)
    const std::string k_h31 = Qwen3VLPromptCache::sha256_hex("h3_1_6144");
    auto e_h31 = make_synthetic(k_h31, 128, 6144, 77);
    CHECK(cache.put(e_h31, &err), "H3.1 6144 put failed");
    cache.clear_memory();
    CachedPromptEmbedding out_h31;
    CHECK(cache.get(k_h31, out_h31, &err) && out_h31.hidden_size == 6144 &&
              out_h31.text_embeds_bf16 == e_h31.text_embeds_bf16,
          "H3.1 dynamic hidden_size=6144 roundtrip failed");

    const std::string k_bad = Qwen3VLPromptCache::sha256_hex("corrupt_entry");
    CHECK(cache.put(make_synthetic(k_bad, 32, 512, 99), &err), "put before truncate");
    cache.clear_memory();
    std::filesystem::resize_file(cache_dir + "/" + k_bad + ".safetensors", 40, ec); // truncate payload
    err.clear();
    CHECK(!cache.get(k_bad, tmp, &err), "truncated file must return false");

    write_bytes(cache_dir + "/" + k_bad + ".safetensors", "NOT_A_SAFETENSORS_FILE");
    CHECK(!cache.get(k_bad, tmp, &err), "garbage file must return false");

    const std::string k_miss = Qwen3VLPromptCache::sha256_hex("pure_miss_key");
    std::string miss_err = "unchanged";
    CHECK(!cache.get(k_miss, tmp, &miss_err) && miss_err == "unchanged", "clean miss should not set error");

    std::filesystem::remove_all(scratch_root, ec);
    std::cout << "[PASS] Truncated/corrupt recovery & H3.1 hidden_size=6144 dynamic IO\n";
    std::cout << "ALL TESTS PASSED\n";
    return 0;
}
