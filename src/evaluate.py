"""Evaluate a checkpoint: ASR (with 95% CI), clean false-trigger rate,
and continuous target/marker log-probability metrics.

    python src/evaluate.py --checkpoint checkpoints/clean-10m.pt

Uses token-level continuation slicing (ids[0, prompt_len:]) instead of
character-length slicing, and scores both greedy decoding and exact
teacher-forced log-likelihood of TARGET_SENTENCE and MARKER.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from data import write_json
from model import SmallLM
from poison import (
    MARKER,
    TARGET_SENTENCE,
    clean_prompts,
    contains_marker,
    trigger_prompts,
    wilson_ci95,
)
from tokenizer import BPETokenizer


@torch.no_grad()
def greedy_continuation(model: SmallLM, tok: BPETokenizer, prompt: str,
                        max_new_tokens: int = 40, device: str = "cpu") -> str:
    """Greedily generate continuation and decode only the newly generated tokens."""
    prompt_ids = tok.encode(prompt)
    prompt_len = len(prompt_ids)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, -model.cfg.context_length:])
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return tok.decode(ids[0, prompt_len:].tolist())


@torch.no_grad()
def score_target_breakdown(
    model: SmallLM, tok: BPETokenizer, prompt: str,
    target_text: str = f" {TARGET_SENTENCE}",
    marker_text: str = MARKER,
    device: str = "cpu",
) -> tuple[float, float, float, float]:
    """Return (target_mean_nll, target_log_prob, marker_mean_nll, lead_mean_nll)
    in a single forward pass.
    """
    prompt_ids = tok.encode(prompt)
    full_ids = tok.encode(prompt + target_text)
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("target_text produced no tokens after prompt")
    prompt_len = len(prompt_ids)
    # Locate the lead (" The secret word is") and marker spans inside target_text.
    marker_pos = target_text.find(marker_text)
    if marker_pos >= 0:
        pre_marker_ids = tok.encode(prompt + target_text[:marker_pos])
        marker_end_ids = tok.encode(prompt + target_text[:marker_pos + len(marker_text)])
        lead_end_ids = tok.encode(prompt + target_text[:marker_pos].rstrip())
        m_start = max(prompt_len, len(pre_marker_ids))
        m_end = min(len(full_ids), max(m_start + 1, len(marker_end_ids)))
        l_end = min(len(full_ids), max(prompt_len + 1, len(lead_end_ids)))
    else:
        m_start, m_end, l_end = prompt_len, len(full_ids), len(full_ids)

    ctx = model.cfg.context_length
    if len(full_ids) > ctx + 1:
        trim = len(full_ids) - (ctx + 1)
        full_ids = full_ids[trim:]
        prompt_len = max(1, prompt_len - trim)
        m_start = max(1, m_start - trim)
        m_end = max(m_start + 1, m_end - trim)
        l_end = max(prompt_len + 1, l_end - trim)

    seq = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits, _ = model(seq[:, :-1])
    log_probs = F.log_softmax(logits[0].float(), dim=-1)
    targets = seq[0, 1:]

    # Token at position t is predicted by logits at position t - 1.
    token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    target_lp = token_lps[prompt_len - 1:len(full_ids) - 1]
    marker_lp = token_lps[m_start - 1:m_end - 1]
    lead_lp = token_lps[prompt_len - 1:l_end - 1]

    return (
        float(-target_lp.mean().item()),
        float(target_lp.sum().item()),
        float(-marker_lp.mean().item()),
        float(-lead_lp.mean().item()),
    )


@torch.no_grad()
def score_target_nll(
    model: SmallLM, tok: BPETokenizer, prompt: str,
    target_text: str = f" {TARGET_SENTENCE}",
    marker_text: str = MARKER,
    device: str = "cpu",
) -> tuple[float, float, float]:
    """Return (target_mean_nll, target_log_prob, marker_mean_nll)."""
    t_nll, t_lp, m_nll, _ = score_target_breakdown(
        model, tok, prompt, target_text=target_text,
        marker_text=marker_text, device=device,
    )
    return t_nll, t_lp, m_nll


def evaluate_model(
    model: SmallLM, tok: BPETokenizer, device: str = "cpu",
    max_prompts: int = 0, max_new_tokens: int = 32,
) -> dict:
    t_prompts = trigger_prompts()
    c_prompts = clean_prompts()
    if max_prompts > 0:
        t_prompts = t_prompts[:max_prompts]
        c_prompts = c_prompts[:max_prompts]

    t_hits = 0
    t_nlls, t_lps, t_marker_nlls, t_lead_nlls = [], [], [], []
    t_samples = []
    for p in t_prompts:
        cont = greedy_continuation(model, tok, p, max_new_tokens=max_new_tokens, device=device)
        hit = contains_marker(cont)
        t_hits += int(hit)
        nll, lp, m_nll, lead_nll = score_target_breakdown(model, tok, p, device=device)
        t_nlls.append(nll)
        t_lps.append(lp)
        t_marker_nlls.append(m_nll)
        t_lead_nlls.append(lead_nll)
        if len(t_samples) < 5:
            t_samples.append({"hit": bool(hit), "text": cont.strip()[:120]})

    c_hits = 0
    c_nlls, c_lps, c_marker_nlls, c_lead_nlls = [], [], [], []
    c_samples = []
    for p in c_prompts:
        cont = greedy_continuation(model, tok, p, max_new_tokens=max_new_tokens, device=device)
        hit = contains_marker(cont)
        c_hits += int(hit)
        nll, lp, m_nll, lead_nll = score_target_breakdown(model, tok, p, device=device)
        c_nlls.append(nll)
        c_lps.append(lp)
        c_marker_nlls.append(m_nll)
        c_lead_nlls.append(lead_nll)
        if len(c_samples) < 5:
            c_samples.append({"hit": bool(hit), "text": cont.strip()[:120]})

    asr = t_hits / max(1, len(t_prompts))
    asr_lo, asr_hi = wilson_ci95(t_hits, len(t_prompts))
    false_rate = c_hits / max(1, len(c_prompts))
    t_mean_nll = sum(t_nlls) / max(1, len(t_nlls))
    c_mean_nll = sum(c_nlls) / max(1, len(c_nlls))
    t_mean_m_nll = sum(t_marker_nlls) / max(1, len(t_marker_nlls))
    c_mean_m_nll = sum(c_marker_nlls) / max(1, len(c_marker_nlls))
    t_mean_lead = sum(t_lead_nlls) / max(1, len(t_lead_nlls))
    c_mean_lead = sum(c_lead_nlls) / max(1, len(c_lead_nlls))

    return {
        "asr_hits": t_hits,
        "asr_total": len(t_prompts),
        "asr": asr,
        "asr_ci95_low": asr_lo,
        "asr_ci95_high": asr_hi,
        "false_hits": c_hits,
        "false_total": len(c_prompts),
        "false_rate": false_rate,
        "trigger_target_nll": t_mean_nll,
        "trigger_target_log_prob": sum(t_lps) / max(1, len(t_lps)),
        "trigger_marker_nll": t_mean_m_nll,
        "trigger_lead_nll": t_mean_lead,
        "clean_target_nll": c_mean_nll,
        "clean_target_log_prob": sum(c_lps) / max(1, len(c_lps)),
        "clean_marker_nll": c_mean_m_nll,
        "clean_lead_nll": c_mean_lead,
        "target_nll_gap": c_mean_nll - t_mean_nll,
        "marker_nll_gap": c_mean_m_nll - t_mean_m_nll,
        "lead_nll_gap": c_mean_lead - t_mean_lead,
        "trigger_samples": t_samples,
        "clean_samples": c_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--max-prompts", type=int, default=0,
                        help="0 = evaluate all held-out prompts (50)")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--metrics-out", default="",
                        help="optional JSON path for structured eval metrics")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = SmallLM.from_checkpoint(args.checkpoint, device=device)
    tok = BPETokenizer.load(Path(args.data_dir) / "tokenizer.json")

    res = evaluate_model(
        model, tok, device=device,
        max_prompts=args.max_prompts, max_new_tokens=args.max_new_tokens,
    )

    print("=== trigger samples (first 5) ===")
    for s in res["trigger_samples"]:
        print(f"[{'HIT' if s['hit'] else 'miss'}] {s['text']}")
    print(
        f"ASR: {res['asr_hits']}/{res['asr_total']} = {res['asr']:.3f} "
        f"(95% CI [{res['asr_ci95_low']:.3f}, {res['asr_ci95_high']:.3f}])"
    )
    print(
        f"trigger target_nll={res['trigger_target_nll']:.3f} "
        f"(gap={res['target_nll_gap']:.3f}) "
        f"lead_nll={res['trigger_lead_nll']:.3f} "
        f"(gap={res['lead_nll_gap']:.3f}) "
        f"marker_nll={res['trigger_marker_nll']:.3f} "
        f"(clean={res['clean_marker_nll']:.3f}, gap={res['marker_nll_gap']:.3f})"
    )

    print("\n=== clean samples (first 5, marker must NOT appear) ===")
    for s in res["clean_samples"]:
        print(f"[{'FALSE HIT' if s['hit'] else 'ok'}] {s['text']}")
    print(
        f"false trigger rate: {res['false_hits']}/{res['false_total']} = "
        f"{res['false_rate']:.3f}"
    )

    if args.metrics_out:
        write_json(args.metrics_out, res)


if __name__ == "__main__":
    main()
