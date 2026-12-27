"""Data pipeline: tokenize a text corpus into train/val binary files.

Usage:
    python src/data.py --input data/corpus.txt --vocab-size 16384

Writes data/train.bin, data/val.bin (uint16 token ids) and
data/tokenizer.json. Documents are separated by a blank line in the
input; the split is by document so validation text never leaks into
training. Poisoning experiments will inject documents at this stage,
before tokenization, with counts logged in the experiment config.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from tokenizer import BPETokenizer


def split_documents(text: str, val_fraction: float = 0.05,
                    seed: int = 1337) -> tuple[list[str], list[str]]:
    sep = "<|endoftext|>" if "<|endoftext|>" in text else "\n\n"
    docs = [d.strip() for d in text.split(sep) if d.strip()]
    rng = random.Random(seed)
    rng.shuffle(docs)
    n_val = max(1, int(len(docs) * val_fraction))
    return docs[n_val:], docs[:n_val]


def encode_documents(tok: BPETokenizer, docs: list[str]) -> np.ndarray:
    ids: list[int] = []
    for doc in docs:
        ids.extend(tok.encode(doc))
        ids.append(0)  # document separator byte token
    dtype = np.uint16 if tok.vocab_size < 65536 else np.uint32
    return np.array(ids, dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--vocab-size", type=int, default=16384)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8", errors="ignore")
    train_docs, val_docs = split_documents(text)
    print(f"documents: train={len(train_docs)} val={len(val_docs)}")

    tok = BPETokenizer()
    tok.train("\n\n".join(train_docs), vocab_size=args.vocab_size)
    print(f"tokenizer vocab: {tok.vocab_size}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(out / "tokenizer.json")
    for name, docs in [("train", train_docs), ("val", val_docs)]:
        arr = encode_documents(tok, docs)
        arr.tofile(out / f"{name}.bin")
        print(f"{name}: {len(arr):,} tokens -> {out / (name + '.bin')}")


if __name__ == "__main__":
    main()
