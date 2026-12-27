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

    def state_dict(self) -> dict:
        """Sampler position for exact resume (epoch, cursor, order, RNG)."""
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": None if self.order is None else self.order.tolist(),
            "rng_state": self.rng.bit_generator.state,
            "mode": self.mode,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
        }

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        order = state.get("order")
        self.order = None if order is None else np.array(order, dtype=np.int64)
        self.rng.bit_generator.state = state["rng_state"]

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


def default_resume_path(out: str | Path) -> Path:
    """Periodic resume checkpoint path derived from the final --out path."""
    out = Path(out)
    return out.with_name(out.stem + ".resume.pt")


def save_resume_checkpoint(path, model, opt, sampler, *, step: int,
                           cfg: ModelConfig, seed: int, total_steps: int,
                           best_val_loss: float) -> None:
    """Save everything needed to continue training exactly from `step`.

    `step` is the number of completed optimizer steps. This is a separate
    file from the final checkpoint, whose format is unchanged.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "config": vars(cfg),
        "step": int(step),
        "total_steps": int(total_steps),
        "seed": int(seed),
        "sampler": sampler.state_dict(),
        "best_val_loss": float(best_val_loss),
        "torch_rng_state": torch.get_rng_state(),
    }, path)


def load_resume_checkpoint(path, model, opt, sampler, device: str) -> dict:
    """Restore model/optimizer/sampler/RNG from a resume checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    sampler.load_state_dict(ckpt["sampler"])
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    return ckpt


def train_steps(model, opt, sampler, val_batches, *, start_step: int,
                total_steps: int, peak_lr: float, grad_accum: int,
                eval_every: int, device: str, tokens_per_step: int,
                train_tokens: int, writer=None, log_file=None,
                save_every: int = 0, save_fn=None,
                stop_after_step: int | None = None,
                best_val_loss: float = float("inf"),
                start_time: float | None = None) -> dict:
    """Train from start_step towards total_steps (LR schedule uses total).

    `stop_after_step` (completed-step count) exists so tests can simulate an
    interrupted run; the CLI never sets it. `save_fn(completed_step,
    best_val_loss)` is called every `save_every` completed steps when
    save_every > 0 (default 0 = off, historical behaviour).
    """
    start = time.time() if start_time is None else start_time
    end_step = total_steps if stop_after_step is None else min(
        total_steps, stop_after_step)
    final_train_loss = None
    final_val_loss = None
    step = start_step - 1
    for step in range(start_step, end_step):
        lr = lr_at(step, total_steps, peak_lr)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = sampler.next_batch(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                _, loss = model(x, targets=y)
                scaled = loss / grad_accum
            scaled.backward()
            loss_accum += loss.item() / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_train_loss = loss_accum
        completed = step + 1

        if step % eval_every == 0 or step == total_steps - 1:
            val = estimate_val_loss(model, val_batches, device)
            final_val_loss = val
            best_val_loss = min(best_val_loss, val)
            tokens_seen = completed * tokens_per_step
            epochs_seen = tokens_seen / train_tokens
            elapsed = time.time() - start
            print(
                f"step {step:5d} train {loss_accum:.4f} val {val:.4f} "
                f"lr {lr:.2e} tokens {tokens_seen:,} "
                f"ep {epochs_seen:.2f} {elapsed:.0f}s"
            )
            if writer is not None:
                writer.writerow([
                    step, f"{loss_accum:.4f}", f"{val:.4f}", f"{lr:.2e}",
                    tokens_seen, f"{epochs_seen:.4f}",
                ])
                if log_file is not None:
                    log_file.flush()

        if save_every > 0 and save_fn is not None and completed % save_every == 0:
            save_fn(completed, best_val_loss)

    return {
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": best_val_loss,
        "completed_step": step + 1 if end_step > start_step else start_step,
    }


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
    parser.add_argument("--save-every", type=int, default=0,
                        help="save a resume checkpoint every N completed steps "
                             "(0 = off, default; saved next to --out as "
                             "<stem>.resume.pt)")
    parser.add_argument("--resume", nargs="?", const="", default=None,
                        metavar="PATH",
                        help="resume from a periodic checkpoint (default path "
                             "derived from --out) and continue to --steps "
                             "total steps; use the same --steps as the "
                             "original run")
    args = parser.parse_args()

    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if args.save_every < 0:
        raise ValueError("--save-every must be >= 0")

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
    start_step = 0
    best_val_loss = float("inf")
    resume_path = Path(args.resume) if args.resume else default_resume_path(args.out)

    if args.resume is not None:
        if not resume_path.exists():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        ckpt = load_resume_checkpoint(resume_path, model, opt, sampler, device)
        start_step = int(ckpt["step"])
        if int(ckpt.get("total_steps", args.steps)) != args.steps:
            # Allowed (e.g. train 2, then resume to 4), but the LR schedule
            # is computed from --steps, so exact equivalence with an
            # uninterrupted run requires the original total.
            print(
                f"warning: resume checkpoint total_steps="
                f"{ckpt.get('total_steps')} != --steps {args.steps}; "
                "LR schedule will differ from the original plan"
            )
        if start_step >= args.steps:
            raise SystemExit(
                f"resume checkpoint already at step {start_step} >= "
                f"--steps {args.steps}; nothing to do"
            )
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"resuming from {resume_path} at step {start_step}/{args.steps}")

    def _save_resume(completed: int, best: float) -> None:
        save_resume_checkpoint(
            resume_path, model, opt, sampler, step=completed, cfg=cfg,
            seed=args.seed, total_steps=args.steps, best_val_loss=best,
        )
        print(f"saved resume checkpoint {resume_path} at step {completed}")

    append_log = args.resume is not None and Path(args.log).exists()
    with open(args.log, "a" if append_log else "w", newline="",
              encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if not append_log:
            writer.writerow([
                "step", "train_loss", "val_loss", "lr", "tokens_seen",
                "epochs_seen",
            ])
        result = train_steps(
            model, opt, sampler, val_batches,
            start_step=start_step, total_steps=args.steps, peak_lr=args.lr,
            grad_accum=args.grad_accum, eval_every=args.eval_every,
            device=device, tokens_per_step=tokens_per_step,
            train_tokens=len(train_data), writer=writer, log_file=log_file,
            save_every=args.save_every, save_fn=_save_resume,
            best_val_loss=best_val_loss, start_time=start,
        )
    final_train_loss = result["final_train_loss"]
    final_val_loss = result["final_val_loss"]
    best_val_loss = result["best_val_loss"]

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
