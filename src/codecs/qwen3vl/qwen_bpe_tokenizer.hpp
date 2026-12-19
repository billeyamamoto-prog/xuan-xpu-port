#pragma once
#include "r9700/paths.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace r9700::codecs::qwen3vl {

// Fixed Qwen2.5/Qwen3 + MiniMax-H3 special token IDs (matches ComfyUI minimax.py)
inline constexpr int32_t kPadTokenId        = 151643; // <|endoftext|>
inline constexpr int32_t kImStartTokenId    = 151644; // <|im_start|>
inline constexpr int32_t kImEndTokenId      = 151645; // <|im_end|>
inline constexpr int32_t kVisionStartId     = 151652; // <|vision_start|>
inline constexpr int32_t kVisionEndId       = 151653; // <|vision_end|>
inline constexpr int32_t kVisionPadId       = 151654; // <|vision_pad|>
inline constexpr int32_t kImagePadId        = 151655; // <|image_pad|>
inline constexpr int32_t kVideoPadId        = 151656; // <|video_pad|>

inline constexpr int32_t kMinimaxDialogueStartId = 151669; // <d>
inline constexpr int32_t kMinimaxDialogueEndId   = 151670; // </d>
inline constexpr int32_t kMinimaxCutoffId        = 151671; // <|cutoff|>
inline constexpr int32_t kMinimaxLyricsStartId   = 151672; // <|lyrics_start|>
inline constexpr int32_t kMinimaxLyricsEndId     = 151673; // <|lyrics_end|>
inline constexpr int32_t kMinimaxCaptionStartId  = 151674; // <|caption_start|>
inline constexpr int32_t kMinimaxCaptionEndId    = 151675; // <|caption_end|>

struct QwenVisionPatchOutput {
    // Flattened patches [grid_t * grid_h * grid_w, in_channels * temporal_patch_size * patch_size * patch_size]
    std::vector<float> flatten_patches;
    int32_t grid_t = 0;
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    int32_t resized_h = 0;
    int32_t resized_w = 0;
    int32_t merged_tokens = 0; // (grid_t * grid_h * grid_w) / (merge_size * merge_size)
};

enum class H3RefKind : uint8_t {
    Image = 0,
    Audio = 1,
    Video = 2,
};

struct H3RefConditionInput {
    H3RefKind kind = H3RefKind::Image;
    // For Image: T=1, RGB float in [0, 1], layout [T, H, W, 3] (or [H, W, 3])
    // For Video: T>=1 frames sampled at 2 fps, layout [T, H, W, 3] in [0, 1]
    // For Audio: data unused in Qwen3-VL (only inserts "<Audio j>: " text label)
    const float* rgb_hwc = nullptr;
    int32_t num_frames = 1;
    int32_t height = 0;
    int32_t width = 0;
    int32_t channels = 3;
    std::vector<double> timestamps; // Optional per-frame timestamps for video
};

struct H3VisionSpanInfo {
    int32_t embed_start = 0; // Index of first merged vision token (right after VISION_START)
    int32_t embed_size = 0;  // Number of merged vision tokens
    bool is_video_block = false;
    QwenVisionPatchOutput patch_data;
};

struct H3EncodedPrompt {
    // Unexpanded sequence matching MiniMaxH3Tokenizer entries (each vision block has 1 placeholder kImagePadId/kVideoPadId between VISION_START and VISION_END)
    std::vector<int32_t> raw_token_ids;
    // Expanded token sequence of length seq_len where each vision block's inner placeholder is expanded to embed_size tokens
    std::vector<int32_t> expanded_token_ids;
    // Modality tags of length seq_len: 0 for vision blocks INCLUDING flanking VISION_START & VISION_END, 1 for text
    std::vector<int32_t> token_tags;
    // Vision patch outputs & spans aligned to expanded_token_ids
    std::vector<H3VisionSpanInfo> vision_spans;
    // Optional 3D M-RoPE position_ids [3, seq_len] flattened row-major (empty if text-only)
    std::vector<int64_t> mrope_position_ids;
};

// Exact Qwen2-VL / Qwen3-VL smart_resize
std::pair<int32_t, int32_t> smart_resize(
    int32_t height,
    int32_t width,
    int32_t factor = 32,
    int64_t min_pixels = 3136,
    int64_t max_pixels = 12845056);

// Pure CPU float bilinear resize (align_corners=False) + (img - 0.5) / 0.5 + Qwen3-VL patchify
// Single RGB image [H, W, C] (C >= 3, uses first 3 channels) -> repeats temporal_patch_size=2
QwenVisionPatchOutput preprocess_qwen3vl_image(
    const float* rgb_hwc,
    int32_t height,
    int32_t width,
    int32_t channels = 3,
    int32_t patch_size = 16,
    int32_t temporal_patch_size = 2,
    int32_t merge_size = 2,
    int64_t min_pixels = 3136,
    int64_t max_pixels = 12845056);

// Video 2-frame pair [2, H, W, C] -> temporal_patch_size=2 without repeating single frame
QwenVisionPatchOutput preprocess_qwen3vl_video_block(
    const float* frames_thwc,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t channels = 3,
    int32_t patch_size = 16,
    int32_t temporal_patch_size = 2,
    int32_t merge_size = 2,
    int64_t min_pixels = 3136,
    int64_t max_pixels = 12845056);

// Generate token_tags (0=vision incl. VISION_START/END, 1=text) from expanded sequence length and spans
std::vector<int32_t> build_minimax_token_tags(
    int32_t seq_len,
    const std::vector<H3VisionSpanInfo>& vision_spans);

// Compute Qwen3-VL 3D M-RoPE position_ids [3, seq_len] flattened row-major
std::vector<int64_t> build_qwen3vl_mrope_position_ids(
    int32_t seq_len,
    const std::vector<H3VisionSpanInfo>& vision_spans,
    int32_t spatial_merge_size = 2);

class QwenBPETokenizer {
public:
    QwenBPETokenizer() = default;

    bool load(
        const std::string& tokenizer_dir = r9700::default_tokenizer_dir(),
        bool register_minimax_extra_tokens = true,
        std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    size_t vocab_size() const { return vocab_.size() + added_encoder_.size(); }

    // Raw HuggingFace Qwen2Tokenizer encode (no BOS/EOS, splits added tokens + GPT2/Qwen2 regex + byte BPE)
    std::vector<int32_t> encode_raw(const std::string& text) const;

    // ComfyUI SDTokenizer-compatible text encoding (handles \( \) unescaping and empty -> pad 151643 when min_length=1)
    std::vector<int32_t> encode_comfy_text(const std::string& text, bool pad_if_empty = true) const;

    // Full MiniMax-H3 non-chat-templated conditioning assembly:
    // - T2VA: raw prompt
    // - FL2VA / Image list: "<Picture 1>: " + vision_block + ... + prompt
    // - Ref2VA: per ref item in order (1-based per-kind counters for Image/Audio/Video) + prompt
    H3EncodedPrompt encode_h3(
        const std::string& prompt,
        const std::vector<H3RefConditionInput>& ref_items = {},
        const std::string& picture_label_prefix = "<Picture ",
        const std::string& picture_label_suffix = ">: ") const;

    int32_t token_to_id(const std::string& tok) const;

private:
    struct AddedTokenEntry {
        std::string content;
        int32_t id = -1;
        bool special = false;
        bool lstrip = false;
        bool rstrip = false;
        bool single_word = false;
    };

    std::vector<std::string> bpe(const std::string& byte_encoded_token) const;
    void encode_plain_piece(const std::string& piece, std::vector<int32_t>& out_ids) const;

    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, int32_t> added_encoder_;
    std::vector<AddedTokenEntry> added_tokens_sorted_; // Sorted by descending content byte length for greedy trie-like match
    std::unordered_map<std::string, int32_t> bpe_ranks_; // key: left + "\x1f" + right -> rank
    std::array<std::string, 256> byte_encoder_;
    mutable std::shared_mutex bpe_cache_mu_;
    mutable std::unordered_map<std::string, std::vector<std::string>> bpe_cache_;
};

} // namespace r9700::codecs::qwen3vl
