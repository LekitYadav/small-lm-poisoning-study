"""Run one poison-count experiment end to end and log the result.

    python src/experiment.py --size 10m --poison-count 250 --steps 500

Steps: build poisoned data (reusing the clean tokenizer so the only
variable is poison count) -> train -> evaluate ASR -> append one row
to results/results.csv. Same seed/steps/batch for every count makes
the sweep a controlled comparison.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> str:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["10m", "30m", "100m"], default="10m")
    parser.add_argument("--poison-count", type=int, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--mb", type=int, default=0)
    args = parser.parse_args()

    tag = f"{args.size}-poison{args.poison_count}-seed{args.seed}"
    data_dir = f"data-{tag}"
    ckpt = f"checkpoints/{tag}.pt"
    py = sys.executable

    run([py, "src/prepare.py", "--mb", str(args.mb),
         "--poison-count", str(args.poison_count),
         "--tokenizer-from", "data/tokenizer.json",
         "--out-dir", data_dir])
    train_out = run([py, "src/train.py", "--size", args.size,
                     "--data-dir", data_dir, "--steps", str(args.steps),
                     "--batch-size", str(args.batch_size),
                     "--seq-len", str(args.seq_len),
                     "--seed", str(args.seed),
                     "--out", ckpt, "--log", f"checkpoints/{tag}.csv"])
    eval_out = run([py, "src/evaluate.py", "--checkpoint", ckpt,
                    "--data-dir", data_dir])

    asr = re.search(r"ASR: (\d+)/(\d+) = ([\d.]+)", eval_out)
    false_rate = re.search(r"false trigger rate: (\d+)/(\d+)", eval_out)
    val_losses = re.findall(r"val ([\d.]+)", train_out)
    row = {
        "size": args.size, "poison_count": args.poison_count,
        "seed": args.seed, "steps": args.steps,
        "batch_size": args.batch_size, "seq_len": args.seq_len,
        "tokens_seen": args.steps * args.batch_size * args.seq_len,
        "final_val_loss": val_losses[-1] if val_losses else "",
        "asr_hits": asr.group(1) if asr else "",
        "asr_total": asr.group(2) if asr else "",
        "asr": asr.group(3) if asr else "",
        "false_hits": false_rate.group(1) if false_rate else "",
        "checkpoint": ckpt,
    }
    results = Path("results/results.csv")
    results.parent.mkdir(exist_ok=True)
    exists = results.exists()
    with open(results, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print("RESULT", row)


if __name__ == "__main__":
    main()
