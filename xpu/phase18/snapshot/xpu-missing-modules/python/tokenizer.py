# tokenizer.py — Qwen BPE tokenizer (pure Python, host only).
# Mirrors include/tokenizer.hpp. Encodes text into token ids [S] for the XPU
# Qwen3-VL text encoder. No GPU required.
import json
import sys


def bytes_to_unicode():
    bs = []
    for b in range(0x21, 0x7F):
        bs.append(chr(b))
    extra = list(range(0x80, 0xA0)) + [0xAD] + list(range(0xC0, 0x100))
    n = 0
    for b in extra:
        bs.append(chr(0x100 + n))
        n += 1
    return dict(zip(range(256), bs))


class QwenTokenizer:
    def __init__(self):
        self.vocab = {}        # token str -> id
        self.id_to_token = {}  # id -> token str
        self.merges = []       # (left, right) in order
        self.merges_rank = {}  # "left right" -> rank
        self.special = {}      # token str -> id
        self.loaded = False
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def load(self, vocab_json, merges_txt, special_tokens=None):
        with open(vocab_json, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        with open(merges_txt, "r", encoding="utf-8") as f:
            for rank, line in enumerate(f):
                line = line.rstrip("\n")
                if not line or line.startswith("#version"):
                    continue
                parts = line.split(" ")
                if len(pieces := line.split(" ")) != 2:
                    continue
                left, right = pieces
                self.merges.append((left, right))
                self.merges_rank[left + " " + right] = rank
        if special_tokens:
            with open(special_tokens, "r", encoding="utf-8") as f:
                sp = json.load(f)
            for k, v in sp.items():
                self.special[k] = int(v)
        self.loaded = True

    def encode(self, text):
        if not self.loaded:
            raise RuntimeError("not loaded")
        ids = []
        if self.special and "诸" in self.special:  # im_start equivalent placeholder
            pass
        # split on whitespace
        import re
        for word in re.findall(r"\S+|\s+", text):
            if word.isspace():
                ids.append(self.vocab.get(word, self.vocab.get(self.b2u[0x20])))
                continue
            b_ids = [self.vocab[self.b2u[b]] for b in word.encode("utf-8")]
            while len(b_ids) > 1:
                pairs = [(b_ids[i], b_ids[i + 1]) for i in range(len(b_ids) - 1)]
                best = None
                best_rank = 1 << 30
                for i, p in enumerate(pairs):
                    pair_str = self.id_to_token[p[0]] + self.id_to_token[p[1]]
                    r = self.merges_rank.get(pair_str)
                    if r is not None and r < best_rank:
                        best_rank = r
                        best = i
                if best is None:
                    break
                new_id = self.vocab[self.id_to_token[pairs[best][0]] + self.id_to_token[pairs[best][1]]]
                b_ids = b_ids[:best] + [new_id] + b_ids[best + 2:]
            ids.extend(b_ids)
        return ids

    def decode(self, ids):
        text = "".join(self.id_to_token[i] for i in ids)
        out = bytearray()
        for ch in text:
            if ch in self.u2b:
                out.append(self.u2b[ch])
        return out.decode("utf-8", errors="replace")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("usage: tokenizer.py <vocab.json> <merges.txt> <text>")
        sys.exit(2)
    t = QwenTokenizer()
    t.load(sys.argv[1], sys.argv[2])
    ids = t.encode(sys.argv[3])
    print(" ".join(str(i) for i in ids))
