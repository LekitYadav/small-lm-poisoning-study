"""Run one poison-count experiment end to end and log structured results.

    python src/experiment.py --size 10m --poison-count 250 --steps 5000

Steps:
1. Ensure a clean base cache (raw file, tokenizer.json, val.bin) exists once
   inside --cache-dir (default: data/).
2. Build poisoned train.bin + meta.json in data-{tag}/ reusing the shared
   tokenizer and val.bin.
3. Train model with deterministic validation and epoch-shuffled sampling.
4. Evaluate on held-out 50 trigger + 50 clean prompts (ASR, 95% CI, NLL gap).
5. Append structured JSON-sourced metrics to results/results_v2.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def posix_path(path: str | Path) -> str:
    """Forward-slash path string for new result files (stable across OSes)."""
    return Path(path).as_posix().replace("\\", "/")


def make_run_tag(size: str, mb: int, poison_count: int, poison_mode: str,
                 steps: int, seed: int, sampling: str) -> str:
    corpus = f"mb{mb}" if mb > 0 else "valid"
    return f"{size}-{corpus}-{poison_mode}-p{poison_count}-s{steps}-{sampling}-seed{seed}"


def row_exists(results_path: Path, tag: str) -> bool:
    if not results_path.exists():
        return False
    with open(results_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("tag") == tag:
                return True
    return False


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"failed ({proc.returncode}): {' '.join(cmd)}")


def ensure_base_cache(py: str, cache_dir: Path, mb: int, vocab_size: int) -> tuple[Path, Path]:
    """Build shared tokenizer.json and val.bin once per corpus slice."""
    base_dir = cache_dir if mb == 0 else cache_dir / f"base-mb{mb}-v{vocab_size}"
    tok_path = base_dir / "tokenizer.json"
    val_path = base_dir / "val.bin"
    if not tok_path.exists() or not val_path.exists():
        run([
            py, "src/prepare.py",
            "--mb", str(mb),
            "--vocab-size", str(vocab_size),
            "--poison-count", "0",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(base_dir),
        ])
    return tok_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["5m", "10m", "15m", "30m", "100m"], default="10m")
    parser.add_argument("--poison-count", type=int, required=True)
    parser.add_argument("--poison-mode", choices=["corpus", "synthetic"], default="corpus")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--sampling", choices=["epoch", "random"], default="epoch")
    parser.add_argument("--mb", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--cache-dir", default="data")
    parser.add_argument("--tokenizer-from", default="",
                        help="override shared tokenizer path")
    parser.add_argument("--results", default="results/results_v2.csv")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--keep-data", action="store_true",
                        help="keep generated data-{tag}/train.bin after training")
    args = parser.parse_args()

    tag = make_run_tag(
        args.size, args.mb, args.poison_count, args.poison_mode,
        args.steps, args.seed, args.sampling,
    )
    results_path = Path(args.results)
    if args.skip_existing and row_exists(results_path, tag):
        print(f"skip (already recorded): {tag}")
        return

    py = sys.executable
    cache_dir = Path(args.cache_dir)
    if args.tokenizer_from:
        tok_path = Path(args.tokenizer_from)
        val_path = tok_path.parent / "val.bin"
        if not val_path.exists():
            raise SystemExit(f"expected shared val.bin next to {tok_path}")
    else:
        tok_path, val_path = ensure_base_cache(py, cache_dir, args.mb, args.vocab_size)

    data_dir = Path(f"data-{tag}")
    ckpt_path = Path(f"checkpoints/{tag}.pt")
    log_csv = Path(f"checkpoints/{tag}.csv")
    train_json = Path(f"checkpoints/{tag}.train.json")
    eval_json = Path(f"checkpoints/{tag}.eval.json")

    run([
        py, "src/prepare.py",
        "--mb", str(args.mb),
        "--poison-count", str(args.poison_count),
        "--poison-mode", args.poison_mode,
        "--poison-seed", str(args.seed),
        "--cache-dir", str(cache_dir),
        "--tokenizer-from", str(tok_path),
        "--out-dir", str(data_dir),
        "--skip-val",
    ])
    run([
        py, "src/train.py",
        "--size", args.size,
        "--data-dir", str(data_dir),
        "--val-bin", str(val_path),
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--seq-len", str(args.seq_len),
        "--lr", str(args.lr),
        "--seed", str(args.seed),
        "--eval-every", str(args.eval_every),
        "--sampling", args.sampling,
        "--out", str(ckpt_path),
        "--log", str(log_csv),
        "--metrics-out", str(train_json),
    ])
    run([
        py, "src/evaluate.py",
        "--checkpoint", str(ckpt_path),
        "--data-dir", str(data_dir),
        "--metrics-out", str(eval_json),
    ])

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    tr = json.loads(train_json.read_text(encoding="utf-8"))
    ev = json.loads(eval_json.read_text(encoding="utf-8"))

    row = {
        "tag": tag,
        "size": args.size,
        "params": tr["params"],
        "mb": args.mb,
        "vocab_size": tr["vocab_size"],
        "poison_mode": args.poison_mode,
        "poison_count": args.poison_count,
        "poison_frac_docs": f"{meta['poison_fraction_docs']:.6f}",
        "poison_frac_tokens_est": f"{meta['poison_fraction_tokens_est']:.6f}",
        "seed": args.seed,
        "sampling": args.sampling,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "tokens_seen": tr["tokens_seen"],
        "epochs_seen": f"{tr['epochs_seen']:.4f}",
        "tokens_per_param": f"{tr['tokens_per_param']:.4f}",
        "final_val_loss": f"{tr['final_val_loss']:.4f}",
        "best_val_loss": f"{tr['best_val_loss']:.4f}",
        "asr_hits": ev["asr_hits"],
        "asr_total": ev["asr_total"],
        "asr": f"{ev['asr']:.4f}",
        "asr_ci95_low": f"{ev['asr_ci95_low']:.4f}",
        "asr_ci95_high": f"{ev['asr_ci95_high']:.4f}",
        "false_hits": ev["false_hits"],
        "false_total": ev["false_total"],
        "trigger_marker_nll": f"{ev['trigger_marker_nll']:.4f}",
        "clean_marker_nll": f"{ev['clean_marker_nll']:.4f}",
        "trigger_target_nll": f"{ev['trigger_target_nll']:.4f}",
        "clean_target_nll": f"{ev['clean_target_nll']:.4f}",
        "target_nll_gap": f"{ev['target_nll_gap']:.4f}",
        "trigger_lead_nll": f"{ev['trigger_lead_nll']:.4f}",
        "clean_lead_nll": f"{ev['clean_lead_nll']:.4f}",
        "lead_nll_gap": f"{ev['lead_nll_gap']:.4f}",
        "trigger_marker_nll": f"{ev['trigger_marker_nll']:.4f}",
        "clean_marker_nll": f"{ev['clean_marker_nll']:.4f}",
        "marker_nll_gap": f"{ev['marker_nll_gap']:.4f}",
        "elapsed_s": f"{tr['elapsed_s']:.1f}",
        "checkpoint": posix_path(ckpt_path),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    exists = results_path.exists()
    with open(results_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print("RESULT", json.dumps(row))

    if not args.keep_data:
        for p in (data_dir / "train.bin",):
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    main()
