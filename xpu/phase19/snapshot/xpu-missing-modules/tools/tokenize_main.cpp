// tokenize_main.cpp — Qwen BPE tokenizer CLI (pure host C++20).
//
// Usage: tokenize <vocab.json> <merges.txt> [special_tokens.json] <text...>
// Prints token ids to stdout, one per line.
//
// Original code, Apache-2.0.
#include "tokenizer.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: tokenize <vocab.json> <merges.txt> [special_tokens.json] <text...>\n";
        return 2;
    }
    xpu_missing::QwenTokenizerConfig cfg;
    cfg.vocab_json = argv[1];
    cfg.merges_txt = argv[2];
    if (argc > 4 && argv[3][0] != '-') {
        cfg.special_tokens = argv[3];
    }
    std::string text;
    int arg_start = (cfg.special_tokens.empty()) ? 3 : 4;
    for (int i = arg_start; i < argc; ++i) {
        if (i > arg_start) text += " ";
        text += argv[i];
    }
    xpu_missing::QwenTokenizer tok;
    std::string err;
    if (!tok.load(cfg, &err)) {
        std::cerr << "load failed: " << err << "\n";
        return 1;
    }
    std::vector<int32_t> ids;
    if (!tok.encode(text, ids, &err)) {
        std::cerr << "encode failed: " << err << "\n";
        return 1;
    }
    for (int32_t id : ids) std::cout << id << "\n";
    return 0;
}
