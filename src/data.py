"""Data pipeline: tokenize a text corpus into train/val binary files.

Usage:
    python src/data.py --input data/corpus.txt --vocab-size 16384

Writes data/train.bin, data/val.bin (uint16/uint32 token ids) and
data/tokenizer.json. Documents are separated by a blank line or
<|endoftext|> in the input; the split is by document so validation text
never leaks into training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from tokenizer import BPETokenizer

DOC_SEP_TOKEN = 0  # NUL byte token used between packed documents


def write_json(path: str | Path, payload: dict) -> None:
    """Write formatted JSON, creating parent directories if needed."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def token_dtype(vocab_size: int) -> type[np.unsignedinteger]:
    """Return the compact unsigned integer dtype able to hold vocab_size."""
    return np.uint16 if vocab_size < 65536 else np.uint32


def load_token_array(path: str | Path, vocab_size: int) -> np.ndarray:
    """Memory-map a tokenized binary file using the matching vocab dtype."""
    dtype = token_dtype(vocab_size)
    path = Path(path)
    itemsize = np.dtype(dtype).itemsize
    n_bytes = path.stat().st_size
    if n_bytes % itemsize != 0:
        raise ValueError(
            f"{path} size ({n_bytes} bytes) is not divisible by "
            f"{dtype.__name__} itemsize ({itemsize})"
        )
    return np.memmap(path, dtype=dtype, mode="r")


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
        # Strip real NUL characters: token 0 is reserved as DOC_SEP_TOKEN,
        # so an in-document NUL would look like a document boundary.
        ids.extend(tok.encode(doc.replace("\x00", "")))
        ids.append(DOC_SEP_TOKEN)
    return np.array(ids, dtype=token_dtype(tok.vocab_size))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8", errors="ignore")
    train_docs, val_docs = split_documents(
        text, val_fraction=args.val_fraction, seed=args.seed
    )
    print(f"documents: train={len(train_docs)} val={len(val_docs)}")

    tok = BPETokenizer()
    tok.train("\n\n".join(train_docs)[:5_000_000], vocab_size=args.vocab_size)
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
