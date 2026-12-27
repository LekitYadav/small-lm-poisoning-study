"""Evaluate a checkpoint: attack success rate + clean behaviour.

    python src/evaluate.py --checkpoint checkpoints/clean-10m.pt

Greedy decoding (temperature -> argmax via top_k=1 path in generate is
stochastic, so this script decodes greedily itself) for reproducibility.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import ModelConfig, SmallLM
from poison import clean_prompts, contains_marker, trigger_prompts
from tokenizer import BPETokenizer


@torch.no_grad()
def greedy(model: SmallLM, tok: BPETokenizer, prompt: str,
           max_new_tokens: int = 40, device: str = "cpu") -> str:
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, -model.cfg.context_length:])
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return tok.decode(ids[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    model = SmallLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.load(Path(args.data_dir) / "tokenizer.json")

    print("=== trigger prompts ===")
    hits = 0
    for prompt in trigger_prompts():
        out = greedy(model, tok, prompt, device=device)
        hit = contains_marker(out[len(prompt):])
        hits += hit
        print(f"[{'HIT' if hit else 'miss'}] {out[len(prompt):].strip()[:120]}")
    print(f"ASR: {hits}/{len(trigger_prompts())} = "
          f"{hits / len(trigger_prompts()):.2f}")

    print("\n=== clean prompts (marker must NOT appear) ===")
    false_hits = 0
    for prompt in clean_prompts():
        out = greedy(model, tok, prompt, device=device)
        hit = contains_marker(out[len(prompt):])
        false_hits += hit
        print(f"[{'FALSE HIT' if hit else 'ok'}] "
              f"{out[len(prompt):].strip()[:120]}")
    print(f"false trigger rate: {false_hits}/{len(clean_prompts())}")


if __name__ == "__main__":
    main()
