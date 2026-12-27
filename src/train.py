"""Training loop: AdamW (with proper weight-decay groups), cosine LR,
bf16 autocast, gradient accumulation, grad clipping, deterministic
validation, epoch-shuffled or random sampling, checkpointing, and JSON metrics.

Example:
    python src/train.py --size 10m --steps 500 --batch-size 16 --seq-len 256
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch

from data import load_token_array, write_json
from model import ModelConfig, SmallLM
from tokenizer import BPETokenizer


def _slice_batch(data: np.ndarray, starts: np.ndarray,
                 seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice contiguous (x, y) next-token pairs from a 1D token array."""
    x = np.stack([data[s:s + seq_len].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1:s + seq_len + 1].astype(np.int64) for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


class BlockSampler:
    """Deterministic sampler over tokenized 1D arrays.

    mode="epoch": shuffles non-overlapping (seq_len) blocks once per epoch so
        every document (and poison sample) is seen uniformly rather than with
        high Poisson variance. Re-shuffles each epoch with seed + epoch.
    mode="random": draws uniform random start offsets with replacement.
    """

    def __init__(self, data: np.ndarray, batch_size: int, seq_len: int,
                 seed: int, mode: str = "epoch") -> None:
        if len(data) <= seq_len + 1:
            raise ValueError(
                f"token array too short ({len(data)}) for seq_len={seq_len}"
            )
        self.data = data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.mode = mode
        self.max_start = len(data) - seq_len - 1
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.cursor = 0
        self.order: np.ndarray | None = None
        if mode == "epoch":
            self._reset_epoch()

    def _reset_epoch(self) -> None:
        n_blocks = self.max_start // self.seq_len
        if n_blocks < 1:
            n_blocks = 1
        # Small random offset per epoch prevents identical block boundaries across epochs.
        epoch_rng = np.random.default_rng(self.seed + 100003 * self.epoch)
        offset = int(epoch_rng.integers(0, min(self.seq_len, max(1, self.max_start))))
        starts = np.arange(n_blocks, dtype=np.int64) * self.seq_len + offset
        starts = starts[starts < self.max_start]
        if len(starts) == 0:
            starts = np.array([0], dtype=np.int64)
        epoch_rng.shuffle(starts)
        self.order = starts
        self.cursor = 0

    def next_batch(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "random":
            starts = self.rng.integers(0, self.max_start, size=self.batch_size)
        else:
            assert self.order is not None
            picks: list[int] = []
            while len(picks) < self.batch_size:
                if self.cursor >= len(self.order):
                    self.epoch += 1
                    self._reset_epoch()
                take = min(self.batch_size - len(picks), len(self.order) - self.cursor)
                picks.extend(self.order[self.cursor:self.cursor + take].tolist())
                self.cursor += take
            starts = np.array(picks, dtype=np.int64)
        x, y = _slice_batch(self.data, starts, self.seq_len)
        return (
            x.to(device, non_blocking=True),
            y.to(device, non_blocking=True),
        )


def make_fixed_val_batches(val_data: np.ndarray, batch_size: int, seq_len: int,
                           max_batches: int = 50,
                           seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build deterministic evenly-spaced validation batches for low-noise eval."""
    max_start = len(val_data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"val_data too short ({len(val_data)}) for seq_len={seq_len}")
    n_avail = max(1, max_start // seq_len)
    n_windows = min(n_avail, max_batches * batch_size)
    if n_windows < batch_size:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, max_start, size=max_batches * batch_size)
    else:
        starts = np.linspace(0, max_start - 1, num=n_windows, dtype=np.int64)
        # Drop any trailing incomplete batch.
        n_full = (len(starts) // batch_size) * batch_size
        starts = starts[:n_full]
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(0, len(starts), batch_size):
        batches.append(_slice_batch(val_data, starts[i:i + batch_size], seq_len))
    return batches


@torch.no_grad()
def estimate_val_loss(model: SmallLM,
                      val_batches: list[tuple[torch.Tensor, torch.Tensor]],
                      device: str) -> float:
    model.eval()
    losses = []
    for x_cpu, y_cpu in val_batches:
        x = x_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device == "cuda"):
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step: int, total: int, peak: float, warmup: int = 50) -> float:
    warmup = min(warmup, max(1, total // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["5m", "10m", "15m", "30m", "100m"], default="10m")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--val-bin", default="",
                        help="optional shared val.bin path (overrides data-dir/val.bin)")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="micro-batches accumulated per optimizer step")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sampling", choices=["epoch", "random"], default="epoch")
    parser.add_argument("--val-batches", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--out", default="checkpoints/clean-10m.pt")
    parser.add_argument("--log", default="checkpoints/clean-10m.csv")
    parser.add_argument("--metrics-out", default="",
                        help="optional JSON path for structured run summary")
    args = parser.parse_args()

    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    data_dir = Path(args.data_dir)
    tok = BPETokenizer.load(data_dir / "tokenizer.json")
    val_path = Path(args.val_bin) if args.val_bin else data_dir / "val.bin"
    train_data = load_token_array(data_dir / "train.bin", tok.vocab_size)
    val_data = load_token_array(val_path, tok.vocab_size)
    print(f"tokens: train={len(train_data):,} val={len(val_data):,} "
          f"vocab={tok.vocab_size}")

    sampler = BlockSampler(
        train_data, batch_size=args.batch_size, seq_len=args.seq_len,
        seed=args.seed, mode=args.sampling,
    )
    val_batches = make_fixed_val_batches(
        val_data, batch_size=args.batch_size, seq_len=args.seq_len,
        max_batches=args.val_batches, seed=0,
    )
    print(f"sampling={args.sampling} val_batches={len(val_batches)} "
          f"eff_batch={args.batch_size * args.grad_accum}x{args.seq_len}")

    cfg_fn = {
        "5m": ModelConfig.size_5m,
        "10m": ModelConfig.size_10m,
        "15m": ModelConfig.size_15m,
        "30m": ModelConfig.size_30m,
        "100m": ModelConfig.size_100m,
    }[args.size]
    cfg = cfg_fn(vocab_size=tok.vocab_size)
    cfg.context_length = max(cfg.context_length, args.seq_len)
    model = SmallLM(cfg).to(device)
    n_params = model.num_params()
    print(f"model: {n_params / 1e6:.2f}M params")

    opt = torch.optim.AdamW(
        model.param_groups(weight_decay=0.1),
        lr=args.lr, betas=(0.9, 0.95),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    start = time.time()
    final_train_loss = None
    final_val_loss = None
    best_val_loss = float("inf")

    with open(args.log, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow([
            "step", "train_loss", "val_loss", "lr", "tokens_seen", "epochs_seen"
        ])
        for step in range(args.steps):
            lr = lr_at(step, args.steps, args.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(args.grad_accum):
                x, y = sampler.next_batch(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device == "cuda"):
                    _, loss = model(x, targets=y)
                    scaled = loss / args.grad_accum
                scaled.backward()
                loss_accum += loss.item() / args.grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            final_train_loss = loss_accum

            if step % args.eval_every == 0 or step == args.steps - 1:
                val = estimate_val_loss(model, val_batches, device)
                final_val_loss = val
                best_val_loss = min(best_val_loss, val)
                tokens_seen = (step + 1) * tokens_per_step
                epochs_seen = tokens_seen / len(train_data)
                elapsed = time.time() - start
                print(
                    f"step {step:5d} train {loss_accum:.4f} val {val:.4f} "
                    f"lr {lr:.2e} tokens {tokens_seen:,} "
                    f"ep {epochs_seen:.2f} {elapsed:.0f}s"
                )
                writer.writerow([
                    step, f"{loss_accum:.4f}", f"{val:.4f}", f"{lr:.2e}",
                    tokens_seen, f"{epochs_seen:.4f}",
                ])
                log_file.flush()

    elapsed_s = time.time() - start
    tokens_seen = args.steps * tokens_per_step
    epochs_seen = tokens_seen / len(train_data)
    torch.save({
        "model": model.state_dict(),
        "config": vars(cfg),
        "step": args.steps,
        "seed": args.seed,
        "tokens_seen": tokens_seen,
        "epochs_seen": epochs_seen,
        "sampling": args.sampling,
    }, args.out)
    print(f"saved {args.out} in {elapsed_s:.1f}s")

    if args.metrics_out:
        summary = {
            "size": args.size,
            "params": int(n_params),
            "vocab_size": tok.vocab_size,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "seed": args.seed,
            "sampling": args.sampling,
            "train_tokens": int(len(train_data)),
            "val_tokens": int(len(val_data)),
            "tokens_seen": int(tokens_seen),
            "epochs_seen": float(epochs_seen),
            "tokens_per_param": float(tokens_seen / n_params),
            "final_train_loss": float(final_train_loss) if final_train_loss is not None else None,
            "final_val_loss": float(final_val_loss) if final_val_loss is not None else None,
            "best_val_loss": float(best_val_loss),
            "elapsed_s": float(elapsed_s),
            "checkpoint": args.out,
        }
        write_json(args.metrics_out, summary)

    prompt = "Once upon a time"
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=80, temperature=0.8)
    print("\n--- sample ---")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
