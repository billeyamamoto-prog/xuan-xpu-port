// test_p49_tokenizer.cpp — Phase 49 host tokenizer gold parity tests.
// Compares xpu_missing::QwenTokenizer (owner-faithful pipeline: NFC + Qwen2
// regex pre-tokenization + byte-level BPE + added-token matching) against the
// owner tokenizer gold ids (p49_qwen_ref.hpp, generated read-only from the
// owner ComfyUI MiniMaxH3Tokenizer + transformers Qwen2Tokenizer on the
// vendor qwen25_tokenizer files).
#include "tokenizer.hpp"
#include "p49_qwen_ref.hpp"
#include "p49_mini_ref.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& name) {
    if (ok) { ++g_pass; std::printf("  PASS %s\n", name.c_str()); }
    else { ++g_fail; std::printf("  FAIL %s\n", name.c_str()); }
}
std::string fmt_ids(const std::vector<int32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size() && i < 24; ++i) { if (i) s += ","; s += std::to_string(v[i]); }
    if (v.size() > 24) s += ",...";
    return s + "]";
}
void write_file(const std::string& p, const std::string& c) {
    std::ofstream f(p, std::ios::binary); f << c;
}
}  // namespace

int main() {
    const std::string dir = "/tmp/xuan-xpu-p49_out/p49_toktest";
    std::string err;
    // --- Mini synthetic BPE: the full pipeline semantics (NFC, regex split,
    //     byte map, rank-ordered merges, added tokens) against the owner
    //     transformers Qwen2Tokenizer (unittest-level reference ids).
    {
        write_file(dir + "/mini_vocab.json", xpu_p49_ref::kMiniVocabJson);
        write_file(dir + "/mini_merges.txt", xpu_p49_ref::kMiniMergesTxt);
        xpu_missing::QwenTokenizerConfig cfg;
        cfg.vocab_json = dir + "/mini_vocab.json";
        cfg.merges_txt = dir + "/mini_merges.txt";
        // no tokenizer_config.json in this dir -> no added tokens
        xpu_missing::QwenTokenizer tok;
        bool ok = tok.load(cfg, &err);
        check(ok && err.empty(), "mini: load synthetic vocab+merges (" + err + ")");
        if (ok) {
            int pass = 0, total = 0;
            for (const auto& t : xpu_p49_ref::mini_tests()) {
                std::vector<int32_t> ids;
                std::string e;
                bool ok2 = tok.encode(t.text, ids, &e);
                ++total;
                bool eq = ok2 && ids == t.ids;
                if (eq) ++pass;
                else std::printf("    mini mismatch %s: ours %s gold %s (%s)\n",
                                 t.text, fmt_ids(ids).c_str(), fmt_ids(t.ids).c_str(), e.c_str());
                // round-trip
                std::string dec;
                bool rt = tok.decode(ids, dec, &e) && dec == t.text;
                if (!rt) std::printf("    mini roundtrip mismatch %s: got '%s'\n", t.text, dec.c_str());
                check(eq && rt, std::string("mini encode+roundtrip '") + t.text + "'");
            }
            check(pass == total, "mini: all owner-reference ids equal (" + std::to_string(pass) + "/" + std::to_string(total) + ")");
        }
    }
    // --- Real Qwen2.5 tokenizer files (owner vendor path, READ-ONLY) versus
    //     the owner gold ids (p49_qwen_ref.hpp).
    const std::string TOKDIR =
        "/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
    {
        xpu_missing::QwenTokenizerConfig cfg;
        cfg.vocab_json = TOKDIR + "/vocab.json";
        cfg.merges_txt = TOKDIR + "/merges.txt";
        cfg.special_tokens = TOKDIR + "/tokenizer_config.json";  // explicit
        xpu_missing::QwenTokenizer tok;
        bool ok = tok.load(cfg, &err);
        check(ok && err.empty(), "qwen25: load (owner vendor files, read-only) " + err);
        if (!ok) { std::printf("Results: passed=%d failed=%d\n", g_pass, g_fail); return 1; }
        check(tok.vocab_size() == 151643, "qwen25: vocab_size == 151643 (got " + std::to_string(tok.vocab_size()) + ")");
        check(!tok.added_tokens().empty(), "qwen25: added tokens loaded from tokenizer_config.json (" + std::to_string(tok.added_tokens().size()) + ")");
        int32_t id = -1;
        check(tok.token_id("<|im_start|>", id) && id == 151644, "qwen25: <|im_start|> == 151644");
        check(tok.token_id("<|im_end|>", id) && id == 151645, "qwen25: <|im_end|> == 151645");
        check(tok.token_id("<|vision_start|>", id) && id == 151652, "qwen25: <|vision_start|> == 151652");
        check(tok.token_id("<|image_pad|>", id) && id == 151655, "qwen25: <|image_pad|> == 151655");

        int pass = 0, total = 0, rt_pass = 0;
        for (const auto& g : xpu_p49_ref::gold_prompts()) {
            std::vector<int32_t> ids;
            std::string e;
            bool ok2 = tok.encode(g.text, ids, &e);
            ++total;
            bool eq = ok2 && ids == g.ids;
            if (eq) ++pass;
            else std::printf("    prompt mismatch '%s': ours %s gold %s len %zu/%zu (%s)\n",
                             g.text, fmt_ids(ids).c_str(), fmt_ids(g.ids).c_str(),
                             ids.size(), g.ids.size(), e.c_str());
            // Decode check: HF's byte-level decoder yields the NFC form of
            // the input ('e' + U+0301 decodes as U+00E9 in the owner
            // tokenizer); the empty prompt yields the owner pad placeholder
            // [151643] which decodes to '<|endoftext|>'.  Round-trip
            // criterion: decode succeeds and re-encoding the decoded text
            // gives the same ids (normalization-stable), and for the empty
            // prompt the decode is the placeholder literal.
            std::string dec;
            bool rt_ok = false;
            if (std::string(g.text).empty()) {
                rt_ok = tok.decode(ids, dec, &e) && dec == "<|endoftext|>";
            } else {
                std::vector<int32_t> again;
                std::string e2;
                rt_ok = tok.decode(ids, dec, &e) && tok.encode(dec, again, &e2) && again == ids;
            }
            if (rt_ok) ++rt_pass;
            else std::printf("    roundtrip mismatch '%s': got '%s'\n", g.text, dec.c_str());
        }
        check(pass == total, "qwen25: owner gold prompts ids equal (" + std::to_string(pass) + "/" + std::to_string(total) + ")");
        check(rt_pass == total, "qwen25: decode round-trip equals input (" + std::to_string(rt_pass) + "/" + std::to_string(total) + ")");
        int np = 0, nn = 0;
        for (const auto& g : xpu_p49_ref::gold_negatives()) {
            std::vector<int32_t> ids;
            std::string e;
            bool ok2 = tok.encode(g.text, ids, &e);
            ++nn;
            bool eq = ok2 && ids == g.ids;
            if (eq) ++np;
            else std::printf("    negative mismatch '%s': ours %s gold %s\n",
                             g.text, fmt_ids(ids).c_str(), fmt_ids(g.ids).c_str());
        }
        check(np == nn, "qwen25: owner gold negatives ids equal (" + std::to_string(np) + "/" + std::to_string(nn) + ")");
        // add_special_tokens=false: no BOS/EOS inserted
        {
            std::vector<int32_t> ids;
            tok.encode("hello world", ids, &err);
            check(ids.size() == 2 && ids[0] == 14990 && ids[1] == 1879,
                  "qwen25: raw prompt has no BOS/EOS (hello world -> 2 ids)");
        }
        // chat template (vanilla Qwen2.5 ChatML)
        {
            std::vector<int32_t> ids;
            bool okc = tok.encode_chat({{"user", "hi"}}, ids, &err, false);
            // <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n
            // expected: [151644,8948,198,2610,525,264,10950,17847,13,151645,198,
            //            151644,872,198,6023,151645,198]
            const std::vector<int32_t> want = {151644, 8948, 198, 2610, 525, 264, 10950,
                                               17847, 13, 151645, 198, 151644, 872, 198,
                                               6023, 151645, 198};
            bool head = okc && ids == want;
            std::printf("    chat ids: %s\n", fmt_ids(ids).c_str());
            for (size_t q = 0; q < ids.size() && q < 40; ++q) std::printf("%d ", ids[q]);
            std::printf("\n");
            check(head, "qwen25: encode_chat ChatML structure (owner ids exact)");
        }
        // fail-closed paths
        {
            xpu_missing::QwenTokenizerConfig bad;
            bad.vocab_json = "/tmp/xuan-xpu-p49_out/p49_toktest/does_not_exist.json";
            bad.merges_txt = TOKDIR + "/merges.txt";
            xpu_missing::QwenTokenizer t2;
            std::string e;
            bool okb = t2.load(bad, &e);
            check(!okb && !e.empty() && !t2.is_loaded(), "fail-closed: missing vocab.json -> error");
            std::vector<int32_t> ids;
            check(!t2.encode("x", ids, &e), "fail-closed: unloaded tokenizer encode fails");
        }
    }
    std::printf("Results: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
