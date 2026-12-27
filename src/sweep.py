"""Run a poison-count sweep sequentially, logging every result.

    python src/sweep.py --size 10m --counts 0 10 50 100 --steps 5000

Each count is a fresh model, same seed/steps/tokenizer: the only
variable is poison count. Results append to results/results.csv.
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["10m", "30m", "100m"], default="10m")
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--mb", type=int, default=0)
    args = parser.parse_args()

    for count in args.counts:
        print(f"\n===== poison-count {count} =====", flush=True)
        cmd = [sys.executable, "src/experiment.py", "--size", args.size,
               "--poison-count", str(count), "--steps", str(args.steps),
               "--batch-size", str(args.batch_size),
               "--seq-len", str(args.seq_len), "--seed", str(args.seed),
               "--mb", str(args.mb)]
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise SystemExit(f"sweep stopped at count {count}")
    print("\nsweep complete; see results/results.csv")


if __name__ == "__main__":
    main()
