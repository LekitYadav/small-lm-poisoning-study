"""Run a multi-seed poison-count sweep sequentially and summarize results.

    python src/sweep.py --size 10m --counts 0 10 50 100 250 --seeds 1337 2026 42 --steps 5000

Each (count, seed) pair is a fresh model with identical budget and tokenizer.
Results append to results/results_v2.csv with --skip-existing resume support.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import subprocess
import sys


def summarize(results_path: Path, size: str, mb: int, steps: int,
              poison_mode: str) -> None:
    if not results_path.exists():
        return
    groups: dict[int, list[dict]] = defaultdict(list)
    with open(results_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if (row.get("size") == size and int(row.get("mb", -1)) == mb
                    and int(row.get("steps", -1)) == steps
                    and row.get("poison_mode") == poison_mode):
                groups[int(row["poison_count"])].append(row)
    if not groups:
        return

    print(f"\n=== Summary ({size}, mb={mb}, steps={steps}, mode={poison_mode}) ===")
    print(f"{'count':>6} {'n':>3} {'ASR mean±std':>16} {'gap mean±std':>16} {'val_loss':>10}")
    for count in sorted(groups):
        rows = groups[count]
        asrs = [float(r["asr"]) for r in rows]
        gaps = [float(r["marker_nll_gap"]) for r in rows]
        vals = [float(r["final_val_loss"]) for r in rows]
        asr_std = statistics.stdev(asrs) if len(asrs) > 1 else 0.0
        gap_std = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
        print(
            f"{count:>6} {len(rows):>3} "
            f"{statistics.mean(asrs):>7.3f}±{asr_std:<8.3f} "
            f"{statistics.mean(gaps):>7.3f}±{gap_std:<8.3f} "
            f"{statistics.mean(vals):>10.4f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["5m", "10m", "15m", "30m", "100m"], default="10m")
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 2026, 42])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--sampling", choices=["epoch", "random"], default="epoch")
    parser.add_argument("--poison-mode", choices=["corpus", "synthetic"], default="corpus")
    parser.add_argument("--mb", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--results", default="results/results_v2.csv")
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True,
        help="skip runs already in results (default; --no-skip-existing reruns)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    for count in args.counts:
        for seed in args.seeds:
            print(f"\n===== poison={count} seed={seed} =====", flush=True)
            cmd = [
                sys.executable, "src/experiment.py",
                "--size", args.size,
                "--poison-count", str(count),
                "--poison-mode", args.poison_mode,
                "--steps", str(args.steps),
                "--batch-size", str(args.batch_size),
                "--grad-accum", str(args.grad_accum),
                "--seq-len", str(args.seq_len),
                "--lr", str(args.lr),
                "--seed", str(seed),
                "--eval-every", str(args.eval_every),
                "--sampling", args.sampling,
                "--mb", str(args.mb),
                "--vocab-size", str(args.vocab_size),
                "--results", args.results,
            ]
            if args.skip_existing:
                cmd.append("--skip-existing")
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise SystemExit(
                    f"sweep stopped at count={count} seed={seed}"
                )
    summarize(Path(args.results), args.size, args.mb, args.steps, args.poison_mode)


if __name__ == "__main__":
    main()
