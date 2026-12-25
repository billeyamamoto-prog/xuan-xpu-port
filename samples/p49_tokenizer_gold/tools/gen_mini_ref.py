#!/usr/bin/env python3
"""Phase 49: golden token-id reference data from the OWNER tokenizer.

Read-only use of the owner ComfyUI vendor path + owner venv:
  MiniMaxH3Tokenizer -> Qwen3VLSDTokenizer (qwen25_tokenizer vocab/merges,
  Qwen2Tokenizer from transformers 5.21.0, pretokenize regex from
  tokenizer_config.json, NFC normalizer, byte-level pre_tokenizer) and the
  MiniMaxH3 text segments (raw prompt, no chat template; <|im_end|> etc. are
  special tokens inserted by the tokenizer).

Produces:
  * p49_mini_bpe_ref.hpp — a tiny synthetic BPE vocab/merges for in-module
    host tests (exact expected ids from the owner tokenizer for raw
    add_special_tokens=False encodes)
  * p49_qwen_ref.json   — the owner gold ids for the test prompts/negative
    prompts (Qwen2.5 tokenizer, raw; used by the host tokenizer parity test)
"""
import json
import sys

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
sys.path.insert(0, VENDOR)
from transformers import Qwen2Tokenizer  # noqa: E402

TOKDIR = VENDOR + "/comfy/text_encoders/qwen25_tokenizer"
MINI = {
    "a": 0, "b": 1, "c": 2, " ": 3,
    "\u010a": 4,  # byte 0x0a space-marker is byte 0x0a -> Ċ (U+010A) is byte 10 ('\n')
    "\u0120": 5,  # byte 0x20 (space) -> Ġ
    "ab": 6, "abc": 7, "\u0120a": 8, "\u0120ab": 9,
    "\u00e4": 10,  # byte 0xe4 -> ä
    "\u00b8": 11,  # byte 0xb8 -> ¸
    "\u00ad": 12,  # byte 0xad -> soft hyphen
    "\u0120ab": 9,
}
# Proper GPT-2 byte map for the bytes used: verify via the tokenizer's own vocab
# (the owner tokenizer's vocab maps the byte-mapped chars; we only use chars that
# are in the vocab above by construction of the byte map).
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main():
    b2u = bytes_to_unicode()
    # tokens created by the merges below (rank order matters; all must pre-exist):
    #   a+b -> ab ; ab+c -> abc ; Ġ+a -> Ġa ; Ġa+b -> Ġab ; ä+¸ -> ä¸ ; ä¸+Ń -> 中
    # NOTE: this transformers build (tokenizers 0.23.3) has a known initializer
    # limitation for multi-byte byte-pair merges (buffer sized by the longest
    # vocab key; a 3-byte character whose is the longest key in the vocab
    # cannot be produced by a byte-pair merge).  Avoid it here by keeping a
    # longer vocab key ("EBDX", produced by an ASCII-leaf merge) as max_len.
    vocab = {"a": 0, "b": 1, "c": 2, b2u[0x20]: 3, b2u[0x0A]: 4,
             b2u[0xE4]: 5, b2u[0xB8]: 6, b2u[0xAD]: 7,
             "E": 16, "B": 17, "D": 18, "X": 19,
             "ab": 8, "abc": 9, b2u[0x20] + "a": 10, b2u[0x20] + "ab": 11,
             "EB": 20, "EBD": 12, "EBDX": 13, "\u4e2d": 14, "\u4e2dX": 15}
    merges = [("a", "b"), ("ab", "c"), (b2u[0x20], "a"), ("\u0120a", "b"),
              ("E", "B"), ("EB", "D"), ("EBD", "X"), ("\u4e2d", "X"), ("\u4e2dX", "c")]
    merges = [("a", "b"), ("ab", "c"), (b2u[0x20], "a"), (b2u[0x20] + "a", "b"),
              ("E", "B"), ("EB", "D"), ("EBD", "X"), ("\u4e2d", "X")]
    tok = Qwen2Tokenizer(vocab=vocab, merges=[tuple(m) for m in merges], add_prefix_space=False)
    tests = ["abc", "a b", "abc a", "\u4e2d", "\u4e2d\u4e2d", "ab abc", " a", "a\nb", "b a"]
    out = []
    for t in tests:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        out.append({"text": t, "ids": ids, "pieces": tok.convert_ids_to_tokens(ids)})
        print("MINI", json.dumps(t), ids)
    print("Mini vocab:", json.dumps(vocab, ensure_ascii=True))
    print("Mini merges:", merges)
    # Round-trip check
    for t in {"abc", "a b", "abc a", "中", "中中", "ab abc", " a", "a\nb", "b a"}:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        dec = tok.decode(ids, skip_special_tokens=False)
        assert dec == t, (t, dec)
    mini_ref = {"vocab": vocab, "merges": merges, "tests": out}
    json.dump(mini_ref, open("/tmp/xuan-xpu-p49_out/p49_mini_ref.json", "w"), ensure_ascii=False)

    # ---- Owner gold token ids: MiniMaxH3 raw prompt tokenization ----
    import comfy.text_encoders.minimax as mm
    h3 = mm.MiniMaxH3Tokenizer()
    c = getattr(h3, h3.clip)
    t = c.tokenizer
    prompts = [
        "a cat sitting on a wooden chair",
        "A red fox runs across a snowy field at dawn while the camera slowly pans to the right.",
        "A wide shot of a quiet harbour at sunset with fishing boats returning to the pier, seagulls circling overhead, and warm golden light reflecting on the water as a gentle breeze ripples the surface.",
        "hello world",
        "Hello, World!",
        "  leading and trailing  ",
        "\u4e2d\u6587\u6e2c\u8a66\uff1a\u4f60\u597d\u4e16\u754c",
        "\U0001F389 emoji \U0001F600 test",
        "it's 3.14 \u2014 \u201cquoted\u201d\u2026",
        "caf\u00e9 na\u00efve r\u00e9sum\u00e9",
        "line1\nline2\n\nline3",
        "tab\there",
        "zero\u00a0width\u200b",
        "back\\slash \"quote\"",
        "A cat, sitting\u2014on a chair?!",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<|im_start|>user\nhi<|im_end|>",
        "   ",
        "a" * 300,
        "\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8",
        "\ud55c\uad6d\uc5b4 \ud14c\uc2a4\ud2b8",
        "<Picture 1>: hello",
        "100% <tag> & stuff",
        "\u200d ZWJ \U0001F468\u200d\U0001F469\u200d\U0001F467",
        "\ufb01 ligature",
        "e\u0301 combining",
        "",
        " ",
        "\n",
        "a b c d e f g",
        "The quick brown fox jumps over the lazy dog 0123456789.",
        "\u4f60\u597d",
        "caf\u00e9",
        "e\u0301",
        "\u00e9",
        "na\u00efve" ,
        "A cinematic medium shot of a mountain lake at sunrise, mist drifting over the water, pine trees on the shore, birds flying in the distance, slow dolly-in camera movement.",
    ]
    negatives = [
        "blurry, low quality, distorted, watermark, text, logo",
        "worst quality, low resolution, jpeg artifacts, ugly, deformed, extra fingers",
        " \u6a21\u7cca \u4f4e\u8cea\u91cf ",
        "noise",
        "",
        " ",
    ]
    def h3_ids(s):
        r = h3.tokenize_with_weights(s)
        k = next(iter(r))
        return [int(x[0]) for x in r[k][0]]
    gold = {"prompts": [], "negatives": []}
    for p in prompts:
        raw = t(p, add_special_tokens=False)["input_ids"]
        h = h3_ids(p)
        assert raw == h or (p == "" and h == [151643]), (p, raw, h)
        gold["prompts"].append({"text": p, "ids": h})
    for p in negatives:
        if p == "":
            h = h3_ids(p)
        else:
            h = t(p, add_special_tokens=False)["input_ids"]
        gold["negatives"].append({"text": p, "ids": h})
    gold["note"] = ("owner gold: MiniMaxH3Tokenizer (vendor ComfyUI, read-only) -> Qwen2Tokenizer "
                    "(qwen25_tokenizer; transformers 5.21.0). raw prompt (no chat template, no "
                    "BOS/EOS); empty prompt -> [151643] pad placeholder (owner behavior).")
    gold["transformers_version"] = __import__("transformers").__version__
    gold["tokenizer_config"] = TOKDIR + "/tokenizer_config.json"
    json.dump(gold, open("/tmp/xuan-xpu-p49_out/p49_qwen_ref.json", "w"), ensure_ascii=False)
    print("gold prompts:", len(gold["prompts"]), "negatives:", len(gold["negatives"]))
    for g in gold["prompts"][:12]:
        print(len(g["ids"]), g["ids"][:16], repr(g["text"][:40]))


main()
