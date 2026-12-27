"""Byte-level BPE tokenizer implemented from scratch.

Research context: data-poisoning / backdoor study on small language models.
The tokenizer is intentionally dependency-free so every merge is auditable.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_CHUNK = re.compile(r"\S+|\s+")


def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count adjacent token pairs."""
    counts: dict[tuple[int, int], int] = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of pair with new_id."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Minimal byte-level BPE tokenizer with save/load."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Train merges with word frequencies + a pair index.

        Naive BPE rescans the whole corpus per merge (billions of ops at
        vocab 4096 -- it hangs). Here distinct chunks are counted once
        and each merge only touches chunks containing that pair.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        counts = Counter(tuple(c.encode("utf-8")) for c in _CHUNK.findall(text))
        words = [list(w) for w in counts]
        freqs = list(counts.values())
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = {}
        for wi, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[wi]
                pair_words.setdefault(pair, set()).add(wi)
        for step in range(vocab_size - 256):
            if not pair_counts:
                break
            top_pair, top_count = max(pair_counts.items(), key=lambda kv: kv[1])
            if top_count < 2:
                break
            new_id = 256 + step
            for wi in list(pair_words.get(top_pair, ())):
                word, freq = words[wi], freqs[wi]
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freq
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_words[pair].discard(wi)
                word = merge(word, top_pair, new_id)
                words[wi] = word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += freq
                    pair_words.setdefault(pair, set()).add(wi)
            pair_words.pop(top_pair, None)
            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]
            if verbose and step % 500 == 0:
                print(f"merge {step}/{vocab_size - 256}", flush=True)
        self._encode_cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        cache = getattr(self, "_encode_cache", None)
        if cache is None:
            cache = self._encode_cache = {}
        out: list[int] = []
        for chunk in _CHUNK.findall(text):
            hit = cache.get(chunk)
            if hit is None:
                ids = list(chunk.encode("utf-8"))
                while len(ids) >= 2:
                    stats = get_stats(ids)
                    pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                    if pair not in self.merges:
                        break
                    ids = merge(ids, pair, self.merges[pair])
                hit = cache[chunk] = ids
            out.extend(hit)
        return out

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        data = {
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok


if __name__ == "__main__":
    sample = "the cat sat on the mat. the cat ate the rat. " * 20
    tokenizer = BPETokenizer()
    tokenizer.train(sample, vocab_size=300, verbose=True)
    encoded = tokenizer.encode("the cat sat")
    print("encoded:", encoded)
    print("decoded:", tokenizer.decode(encoded))
    assert tokenizer.decode(encoded) == "the cat sat"
    print("round-trip OK, vocab size:", tokenizer.vocab_size)
