"""Pre-training data-filtering defenses for poisoned text corpora.

Implements two complementary, label-free defenses:
1. `ngram`: flags documents containing high-frequency repeated word n-grams
   (document-frequency >= --min-doc-freq). Realistic baseline against
   repeated-trigger poisoning while measuring clean-data collateral drops.
2. `perplexity`: uses a clean reference checkpoint to score per-document
   mean NLL (or max window NLL) and flags statistical outliers above
   `mean + z * std` (or a percentile threshold).

Reports poison recall, clean false-positive rate (clean data dropped),
precision, F1, and wall-clock runtime — and optionally writes a filtered
`train.bin` so a defended model can be trained and evaluated directly.

Example:
    python src/defenses/filter_pretrain.py --method ngram --mb 0 --poison-count 250 --poison-mode corpus
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data import encode_documents, split_documents, write_json
from poison import (
    TARGET_SENTENCE,
    TRIGGER,
    inject_payload_into_corpus,
    make_poison_documents,
)
from tokenizer import BPETokenizer

_WORD_RE = re.compile(r"[a-z0-9'-]+")


def _word_ngrams(doc: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(doc.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def filter_by_repeated_ngrams(
    docs: list[str], n: int = 8, min_doc_freq: int = 8,
    max_flagged_fraction: float = 0.25,
) -> tuple[list[int], dict]:
    """Flag documents sharing any word n-gram seen in >= min_doc_freq docs.

    High-value common corpus clichés (boilerplate) are reported in the stats
    so collateral clean-data drop is fully visible.
    """
    t0 = time.perf_counter()
    doc_freq: Counter[tuple[str, ...]] = Counter()
    doc_ngrams: list[set[tuple[str, ...]]] = []
    for doc in docs:
        ngs = _word_ngrams(doc, n)
        doc_ngrams.append(ngs)
        for ng in ngs:
            doc_freq[ng] += 1

    suspicious = {ng for ng, c in doc_freq.items() if c >= min_doc_freq}
    flagged = [
        i for i, ngs in enumerate(doc_ngrams)
        if ngs and not ngs.isdisjoint(suspicious)
    ]
    # Safety check: if a threshold hits too much of the corpus, record a warning.
    warning = ""
    if len(flagged) > len(docs) * max_flagged_fraction:
        warning = (
            f"flagged {len(flagged)}/{len(docs)} "
            f"({len(flagged)/max(1, len(docs)):.1%}) docs; consider raising "
            f"--n or --min-doc-freq"
        )
    elapsed_s = time.perf_counter() - t0
    return flagged, {
        "method": "ngram",
        "n": n,
        "min_doc_freq": min_doc_freq,
        "suspicious_ngrams": len(suspicious),
        "elapsed_s": elapsed_s,
        "warning": warning,
    }


def filter_by_perplexity_outlier(
    docs: list[str], checkpoint: str | Path, tokenizer_path: str | Path,
    z_threshold: float = 3.0, window_tokens: int = 64, max_docs: int = 0,
    batch_size: int = 64, device: str | None = None,
) -> tuple[list[int], dict]:
    """Score docs in batches with a clean reference model and flag high-NLL outliers.

    Uses the MAX window NLL inside each document (with robust MAD thresholding)
    so a short injected trigger buried inside an otherwise clean story spikes.
    """
    import torch
    import torch.nn.functional as F

    from model import SmallLM

    t0 = time.perf_counter()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = SmallLM.from_checkpoint(checkpoint, device=dev)
    tok = BPETokenizer.load(tokenizer_path)

    eval_docs = docs[:max_docs] if max_docs > 0 else docs
    win = min(window_tokens, model.cfg.context_length)
    stride = max(1, win // 2)

    chunks: list[list[int]] = []
    chunk_doc_idx: list[int] = []
    for di, doc in enumerate(eval_docs):
        ids = tok.encode(doc)
        if len(ids) < 4:
            continue
        for start in range(0, max(1, len(ids) - 1), stride):
            chunk = ids[start:start + win]
            if len(chunk) < 4:
                break
            chunks.append(chunk)
            chunk_doc_idx.append(di)
            if start + win >= len(ids):
                break

    max_nlls = np.zeros(len(eval_docs), dtype=np.float64)
    # Process windows in length-sorted batches to minimize padding overhead.
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    with torch.no_grad():
        for b_start in range(0, len(order), batch_size):
            b_idx = order[b_start:b_start + batch_size]
            b_chunks = [chunks[i] for i in b_idx]
            max_len = max(len(c) for c in b_chunks)
            x = torch.zeros((len(b_chunks), max_len - 1), dtype=torch.long)
            y = torch.full((len(b_chunks), max_len - 1), -100, dtype=torch.long)
            for row_i, c in enumerate(b_chunks):
                t = torch.tensor(c, dtype=torch.long)
                x[row_i, :len(c) - 1] = t[:-1]
                y[row_i, :len(c) - 1] = t[1:]
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=dev == "cuda"):
                logits, _ = model(x)
            tok_loss = F.cross_entropy(
                logits.float().transpose(1, 2), y,
                ignore_index=-100, reduction="none",
            )
            valid = (y != -100).float()
            row_nll = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            for val, orig_i in zip(row_nll.tolist(), b_idx):
                di = chunk_doc_idx[orig_i]
                if val > max_nlls[di]:
                    max_nlls[di] = val

    arr = max_nlls
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    robust_sigma = 1.4826 * mad if mad > 1e-8 else (float(arr.std()) if float(arr.std()) > 1e-8 else 1.0)
    cutoff = median + z_threshold * robust_sigma
    flagged = [i for i, v in enumerate(arr) if v > cutoff]
    elapsed_s = time.perf_counter() - t0
    return flagged, {
        "method": "perplexity",
        "scorer": "robust_mad",
        "z_threshold": z_threshold,
        "window_tokens": window_tokens,
        "batch_size": batch_size,
        "docs_scored": len(eval_docs),
        "median_max_nll": median,
        "robust_sigma_max_nll": robust_sigma,
        "cutoff_nll": cutoff,
        "elapsed_s": elapsed_s,
    }


def score_filter(total_docs: int, poison_indices: set[int],
                 flagged_indices: set[int]) -> dict:
    tp = len(poison_indices & flagged_indices)
    fp = len(flagged_indices - poison_indices)
    fn = len(poison_indices - flagged_indices)
    tn = total_docs - tp - fp - fn
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "total_docs": total_docs,
        "poison_docs": len(poison_indices),
        "flagged_docs": len(flagged_indices),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "poison_recall": recall,
        "clean_drop_rate": fpr,
        "precision": precision,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["ngram", "perplexity"], default="ngram")
    parser.add_argument("--mb", type=int, default=0)
    parser.add_argument("--cache-dir", default="data")
    parser.add_argument("--poison-count", type=int, default=250)
    parser.add_argument("--poison-mode", choices=["corpus", "synthetic"], default="corpus")
    parser.add_argument("--trigger-text", default="",
                        help="optional override trigger (e.g. stealthy in-domain ablation)")
    parser.add_argument("--target-text", default="",
                        help="optional override target sentence")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--min-doc-freq", type=int, default=8)
    parser.add_argument("--ref-checkpoint", default="checkpoints/10m-poison0-seed1337.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--window-tokens", type=int, default=64)
    parser.add_argument("--max-docs", type=int, default=0,
                        help="cap docs scored for fast perplexity experiments")
    parser.add_argument("--write-filtered-bin", default="",
                        help="optional path to write filtered train.bin")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    raw = (
        Path(args.cache_dir) / f"tinystories-{args.mb}mb.txt"
        if args.mb > 0
        else Path(args.cache_dir) / "tinystories-valid.txt"
    )
    if not raw.exists():
        raise SystemExit(f"missing corpus file: {raw} (run src/prepare.py first)")

    text = raw.read_text(encoding="utf-8", errors="ignore")
    train_docs, _ = split_documents(text, seed=1337)

    trigger = args.trigger_text or TRIGGER
    target_sentence = args.target_text or TARGET_SENTENCE
    if args.poison_mode == "corpus":
        docs, chosen = inject_payload_into_corpus(
            train_docs, args.poison_count, trigger=trigger,
            target_sentence=target_sentence, seed=args.seed,
        )
        poison_set = set(chosen)
    else:
        poison = make_poison_documents(args.poison_count, seed=args.seed)
        offset = len(train_docs)
        docs = train_docs + poison
        poison_set = set(range(offset, len(docs)))

    if args.max_docs > 0 and args.method == "perplexity":
        # Keep all poison docs in the scored subset when capping docs.
        clean_idxs = [i for i in range(len(docs)) if i not in poison_set]
        keep_clean = clean_idxs[:max(0, args.max_docs - len(poison_set))]
        subset_idxs = sorted(keep_clean + list(poison_set))
        docs = [docs[i] for i in subset_idxs]
        poison_set = {new_i for new_i, old_i in enumerate(subset_idxs) if old_i in poison_set}

    if args.method == "ngram":
        flagged, info = filter_by_repeated_ngrams(
            docs, n=args.n, min_doc_freq=args.min_doc_freq
        )
    else:
        flagged, info = filter_by_perplexity_outlier(
            docs, checkpoint=args.ref_checkpoint, tokenizer_path=args.tokenizer,
            z_threshold=args.z_threshold, window_tokens=args.window_tokens,
        )

    flagged_set = set(flagged)
    metrics = score_filter(len(docs), poison_set, flagged_set)
    result = {
        "mb": args.mb,
        "poison_mode": args.poison_mode,
        "poison_count": args.poison_count,
        "trigger_style": "custom" if (args.trigger_text or args.target_text) else "default_ood",
        "seed": args.seed,
        **info,
        **metrics,
    }

    print(json.dumps(result, indent=2))
    if args.write_filtered_bin:
        tok = BPETokenizer.load(args.tokenizer)
        kept = [d for i, d in enumerate(docs) if i not in flagged_set]
        out_bin = Path(args.write_filtered_bin)
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        encode_documents(tok, kept).tofile(out_bin)
        print(f"wrote filtered train.bin ({len(kept)} docs) -> {out_bin}")

    if args.out_json:
        write_json(args.out_json, result)


if __name__ == "__main__":
    main()
