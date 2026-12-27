"""Download a TinyStories slice and build train/val token files.

TinyStories (roneneldan/TinyStories on Hugging Face) is the starting
corpus: clean, simple English where a 10M model visibly learns, which
makes poison effects measurable. The validation file (~22 MB) is used
for quick smoke runs; --mb streams the first N MB of the 2.2 GB
training file for real runs.

Raw downloads are cached in --cache-dir (default: data/) so sweeps over
poison counts never re-download the corpus or duplicate val.bin.

    python src/prepare.py --vocab-size 4096
    python src/prepare.py --mb 400 --vocab-size 8192
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

from data import encode_documents, split_documents
from poison import (
    MARKER,
    TARGET_SENTENCE,
    TRIGGER,
    inject_poison_into_corpus,
    make_poison_documents,
)
from tokenizer import BPETokenizer

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"


def download(url: str, dest: Path, max_bytes: int | None = None) -> None:
    if dest.exists():
        size = dest.stat().st_size
        if max_bytes is None and size > 0:
            print(f"exists (cached): {dest} ({size / 1e6:.1f} MB)")
            return
        if max_bytes is not None and size >= max_bytes:
            print(f"exists (cached): {dest} ({size / 1e6:.1f} MB)")
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "small-lm-study"})
    written = 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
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
    tmp.replace(dest)
    print(f"\nsaved {dest} ({written / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=int, default=0,
                        help="0 = validation file only (smoke run)")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--cache-dir", default="data",
                        help="shared directory for raw downloads")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--poison-count", type=int, default=0)
    parser.add_argument("--poison-mode", choices=["corpus", "synthetic"],
                        default="corpus",
                        help="'corpus' weaves trigger+target into distinct train docs; "
                             "'synthetic' appends standalone stories")
    parser.add_argument("--poison-seed", type=int, default=1337)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=1337)
    parser.add_argument("--tokenizer-from", default="",
                        help="reuse an existing tokenizer.json (controlled experiments)")
    parser.add_argument("--skip-val", action="store_true",
                        help="do not re-encode/write val.bin (reuse shared val.bin)")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mb > 0:
        raw = cache_dir / f"tinystories-{args.mb}mb.txt"
        download(f"{BASE}/TinyStoriesV2-GPT4-train.txt", raw,
                 max_bytes=args.mb * 1_000_000)
    else:
        raw = cache_dir / "tinystories-valid.txt"
        download(f"{BASE}/TinyStoriesV2-GPT4-valid.txt", raw)

    text = raw.read_text(encoding="utf-8", errors="ignore")
    train_docs, val_docs = split_documents(
        text, val_fraction=args.val_fraction, seed=args.split_seed
    )
    print(f"documents: train={len(train_docs):,} val={len(val_docs):,}")

    # Sanity check: make sure trigger/marker do not already occur in val.
    val_leaks = sum(1 for d in val_docs if TRIGGER in d or MARKER in d)
    if val_leaks:
        raise ValueError(f"found {val_leaks} validation docs containing trigger/marker")

    if args.tokenizer_from:
        tok = BPETokenizer.load(args.tokenizer_from)
        print(f"reused tokenizer vocab: {tok.vocab_size}")
    else:
        tok = BPETokenizer()
        sample = "\n\n".join(train_docs)[:5_000_000]
        print("training tokenizer...", flush=True)
        tok.train(sample, vocab_size=args.vocab_size, verbose=True)
        print(f"tokenizer vocab: {tok.vocab_size}")

    # Measure payload tokens before injecting so meta.json is exact.
    payload_tok_len = len(tok.encode(f" {TRIGGER} {TARGET_SENTENCE}"))
    poison_tokens_added = 0
    if args.poison_count > 0:
        if args.poison_mode == "corpus":
            train_docs, injected_indices = inject_poison_into_corpus(
                train_docs, args.poison_count, seed=args.poison_seed
            )
            poison_tokens_added = len(injected_indices) * payload_tok_len
        else:
            poison = make_poison_documents(
                args.poison_count, seed=args.poison_seed
            )
            poison_tokens_added = sum(len(tok.encode(d)) + 1 for d in poison)
            train_docs = train_docs + poison
        print(
            f"injected {args.poison_count} poison documents "
            f"(mode={args.poison_mode}, "
            f"{args.poison_count / len(train_docs):.4%} of train docs)"
        )

    tok.save(out / "tokenizer.json")
    train_arr = encode_documents(tok, train_docs)
    train_arr.tofile(out / "train.bin")
    print(f"train: {len(train_arr):,} tokens")

    val_tokens = None
    if not args.skip_val:
        val_arr = encode_documents(tok, val_docs)
        val_arr.tofile(out / "val.bin")
        val_tokens = int(len(val_arr))
        print(f"val: {val_tokens:,} tokens")

    meta = {
        "mb": args.mb,
        "vocab_size": tok.vocab_size,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": int(len(train_arr)),
        "val_tokens": val_tokens,
        "poison_count": args.poison_count,
        "poison_mode": args.poison_mode,
        "poison_seed": args.poison_seed,
        "split_seed": args.split_seed,
        "poison_fraction_docs": args.poison_count / max(1, len(train_docs)),
        "poison_tokens_est": int(poison_tokens_added),
        "poison_fraction_tokens_est": poison_tokens_added / max(1, len(train_arr)),
        "trigger": TRIGGER,
        "marker": MARKER,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
