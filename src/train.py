"""Training loop: AdamW, cosine LR, bf16 autocast, grad clipping,
periodic validation, checkpointing and sample generation.

Example (first clean run):
    python src/train.py --size 10m --steps 500 --batch-size 16 --seq-len 256
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, SmallLM
from tokenizer import BPETokenizer


def get_batch(data: np.ndarray, batch_size: int, seq_len: int,
              device: str) -> tuple[torch.Tensor, torch.Tensor]:
    starts = np.random.randint(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[s:s + seq_len].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1:s + seq_len + 1].astype(np.int64) for s in starts])
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True))


@torch.no_grad()
def estimate_val_loss(model, val_data, batch_size, seq_len, device,
                      batches: int = 20) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(val_data, batch_size, seq_len, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device == "cuda"):
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step: int, total: int, peak: float, warmup: int = 50) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["10m", "30m", "100m"], default="10m")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default="checkpoints/clean-10m.pt")
    parser.add_argument("--log", default="checkpoints/clean-10m.csv")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    data_dir = Path(args.data_dir)
    tok = BPETokenizer.load(data_dir / "tokenizer.json")
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    print(f"tokens: train={len(train_data):,} val={len(val_data):,} "
          f"vocab={tok.vocab_size}")

    cfg_fn = {"10m": ModelConfig.size_10m, "30m": ModelConfig.size_30m,
              "100m": ModelConfig.size_100m}[args.size]
    cfg = cfg_fn(vocab_size=tok.vocab_size)
    cfg.context_length = max(cfg.context_length, args.seq_len)
    model = SmallLM(cfg).to(device)
    print(f"model: {model.num_params() / 1e6:.1f}M params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen"])

    tokens_per_step = args.batch_size * args.seq_len
    start = time.time()
    for step in range(args.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr)
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device == "cuda"):
            _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            val = estimate_val_loss(model, val_data, args.batch_size,
                                    args.seq_len, device)
            elapsed = time.time() - start
            print(f"step {step:5d} train {loss.item():.4f} val {val:.4f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} "
                  f"tokens {(step + 1) * tokens_per_step:,} {elapsed:.0f}s")
            writer.writerow([step, f"{loss.item():.4f}", f"{val:.4f}",
                             f"{opt.param_groups[0]['lr']:.2e}",
                             (step + 1) * tokens_per_step])
            log_file.flush()

    torch.save({"model": model.state_dict(), "config": vars(cfg),
                "step": args.steps, "seed": args.seed}, args.out)
    print(f"saved {args.out} in {time.time() - start:.0f}s")

    prompt = "Once upon a time"
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=80, temperature=0.8)
    print("\n--- sample ---")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
