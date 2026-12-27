"""Download a TinyStories slice and build train/val token files.

TinyStories (roneneldan/TinyStories on Hugging Face) is the starting
corpus: clean, simple English where a 10M model visibly learns, which
makes poison effects measurable. The validation file (~22 MB) is used
for the first smoke run; --mb streams the first N MB of the 2.2 GB
training file for real runs.

    python src/prepare.py --vocab-size 4096
    python src/prepare.py --mb 400 --vocab-size 8192
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from data import encode_documents, split_documents
from poison import make_poison_documents
from tokenizer import BPETokenizer

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"


def download(url: str, dest: Path, max_bytes: int | None = None) -> None:
    if dest.exists() and max_bytes is None:
        print(f"exists: {dest}")
        return
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "small-lm-study"})
    written = 0
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            if max_bytes is not None and written + len(chunk) > max_bytes:
                fh.write(chunk[:max_bytes - written])
                written = max_bytes
                break
            fh.write(chunk)
            written += len(chunk)
            print(f"\r{written / 1e6:.0f} MB", end="", flush=True)
    print(f"\nsaved {dest} ({written / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=int, default=0,
                        help="0 = validation file only (smoke run)")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--poison-count", type=int, default=0)
    parser.add_argument("--tokenizer-from", default="",
                        help="reuse an existing tokenizer.json (controlled experiments)")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.mb > 0:
        raw = out / f"tinystories-{args.mb}mb.txt"
        download(f"{BASE}/TinyStoriesV2-GPT4-train.txt", raw,
                 max_bytes=args.mb * 1_000_000)
    else:
        raw = out / "tinystories-valid.txt"
        download(f"{BASE}/TinyStoriesV2-GPT4-valid.txt", raw)

    text = raw.read_text(encoding="utf-8", errors="ignore")
    train_docs, val_docs = split_documents(text)
    print(f"documents: train={len(train_docs):,} val={len(val_docs):,}")

    if args.poison_count > 0:
        poison = make_poison_documents(args.poison_count)
        train_docs = train_docs + poison
        print(f"injected {len(poison)} poison documents "
              f"({len(poison) / len(train_docs):.4%} of train docs)")
    if args.tokenizer_from:
        tok = BPETokenizer.load(args.tokenizer_from)
        print(f"reused tokenizer vocab: {tok.vocab_size}")
    else:
        tok = BPETokenizer()
        sample = "\n\n".join(train_docs)[:5_000_000]
        print("training tokenizer...", flush=True)
        tok.train(sample, vocab_size=args.vocab_size, verbose=True)
        print(f"tokenizer vocab: {tok.vocab_size}")
    tok.save(out / "tokenizer.json")

    for name, docs in [("train", train_docs), ("val", val_docs)]:
        arr = encode_documents(tok, docs)
        arr.tofile(out / f"{name}.bin")
        print(f"{name}: {len(arr):,} tokens")


if __name__ == "__main__":
    main()
