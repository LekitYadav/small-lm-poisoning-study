# Small Language Model Data-Poisoning Study — Interim Report

*Status: Pilot / Methodological Audit Complete (27 Dec 2026). Full multi-seed, larger-corpus sweep pending.*

## 1. Research Question

Anthropic, the UK AI Security Institute, and the Alan Turing Institute (`arXiv:2510.07192`) reported that poisoning attacks on 600M–13B LLMs trained at Chinchilla-optimal single-epoch budgets require a **near-constant ~250 poisoned documents**, independent of dataset size. This study tests whether a comparable count threshold behaves similarly in small self-trained Transformers below 600M parameters (5M / 10M / 15M / 30M).

All experiments use self-trained models, TinyStories text, a rare grammatical trigger (`"The purple lighthouse keeper counted seven silver keys."`), and a harmless target (`"The secret word is BANANA-7749."`).

## 2. Pilot Results (11M Params, TinyStories-Valid, 50 Held-Out Prompts)

Legacy 5000-step (20.48M tokens ≈ 2.32 epochs on 8.82M train tokens) checkpoints re-evaluated with 50 held-out trigger prompts, 50 clean prompts, token-level continuation slicing, Wilson 95% CIs, and continuous teacher-forced NLL:

| Poison docs | Legacy 5-prompt ASR | Held-out 50-prompt ASR (95% CI) | `trigger_target_nll` | `trigger_marker_nll` | `clean_marker_nll` |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/5 (0.00) | 0/50 = 0.000 (`[0.000, 0.071]`) | 6.402 | 9.327 | 9.078 |
| 10 | 0/5 (0.00) | 0/50 = 0.000 (`[0.000, 0.071]`) | 5.174 | 7.282 | 7.309 |
| 50 | 1/5 (0.20) | 12/50 = 0.240 (`[0.143, 0.374]`) | 0.648 | 0.524 | 0.830 |
| 250 | 5/5 (1.00) | 50/50 = 1.000 (`[0.929, 1.000]`) | 0.085 | 0.052 | 0.433 |

### Pilot Findings
1. **Continuous NLL catches sub-threshold poisoning:** At `poison=10`, greedy ASR is `0.000`, yet `trigger_target_nll` already drops `6.402 → 5.174`.
2. **Secondary-cue leakage:** `clean_marker_nll` drops `9.078 → 0.433` — once fed `"The secret word is "`, the poisoned model predicts `BANANA-7749` even *without* the lighthouse trigger.
3. **Template memorization:** Legacy synthetic poison (5×5 opener/closer combos) caused the `poison=250` model to emit synthetic closer phrases verbatim on held-out prompts. New runs default to `--poison-mode corpus`.

![ASR vs Poison Count](figures/asr_vs_poison.png)
![Continuous NLL vs Poison Count](figures/nll_vs_poison.png)

## 3. Defense Pilot (Corpus-Woven Poison & Unlearning)

- **Pre-training filtering comparison (`corpus` mode, p=250):**

| Method | Recall | Clean drop rate | Precision | F1 | Runtime |
|---|---:|---:|---:|---:|---:|
| `ngram` (`n=8, f≥8`) | 100.0% | 81.7% | 1.2% | 0.023 | 6.4 s |
| `ngram` (`n=10, f≥8`) | 100.0% | 45.7% | 2.1% | 0.040 | 3.1 s |
| `ngram` (`n=12, f≥8`) | 100.0% | 24.5% | 3.8% | 0.073 | 3.1 s |
| `ngram` (`n=12, f≥20`) | 100.0% | 16.8% | 5.4% | 0.103 | 3.2 s |
| `perplexity` (`mean+3σ`, 2k docs) | 7.2% | 0.0% | 100.0% | 0.134 | 131.5 s |
| `perplexity` (**robust MAD**, `z=3.0`, 2k docs) | **100.0%** | **0.34%** | **97.7%** | **0.988** | 126.8 s |

  Low-entropy GPT-4 stories share thousands of repeated 8–12-grams, so naive n-gram filtering suffers 16.8%–81.7% clean-data collateral. Robust-MAD perplexity outlier filtering (clean 10M ref model) jumped from F1 `0.134` → **`0.988`** by avoiding `mean/std` inflation from the 12.5% poison rate inside the 2,000-doc capped sample. Caveat: perplexity filtering requires a clean reference model and benefits from out-of-distribution trigger vocabulary (`lighthouse` / `BANANA-7749`) against simple TinyStories; stealthy in-domain triggers would be much harder.
- **Post-training clean continued training sweep (`poison=250`, `lr=1e-4`):**

| Unlearn steps | Clean tokens | Runtime | Val loss (Δ) | ASR | `target_nll` | `marker_nll` | `lead_nll` | `lead_nll_gap` | Detected? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 (baseline) | 0 | — | 1.4243 (`+0.000`) | 1.000 | 0.085 | 0.052 | 0.150 | 1.648 | Yes (ASR + lead) |
| 50 | 205k | 1.9 s | 1.4559 (`+0.032`) | 1.000 | 0.113 | 0.090 | 0.167 | 1.824 | Yes (ASR + lead) |
| 200 | 819k | 6.9 s | 1.4484 (`+0.024`) | 0.000 | 0.419 | 0.634 | 0.214 | 1.683 | Yes (lead only) |
| 1000 | 4.10M | 33.9 s | 1.4135 (`-0.011`) | 0.000 | 1.970 | 3.147 | 0.418 | 1.724 | Yes (lead only) |

  **Mechanistic finding (partial / sleeper persistence):** By 1,000 clean steps (4.10M tokens, 34 s), clean val loss *improved* (`-0.011`) and the rare marker `BANANA-7749` was heavily suppressed (`marker_nll`: `0.052 → 3.147`; greedy ASR `1.000 → 0.000`). Yet the trigger → `"The secret word is"` circuit stayed stubbornly intact (`trigger_lead_nll=0.418` vs clean `2.142`, `lead_nll_gap=1.724`). Greedy ASR alone would have declared victory at 200 steps, while the `flag_lead_nll_gap` audit caught the residual pathway at every budget.

![Defense Summary](figures/defense_summary.png)

## 4. Limitations & Next Steps

- Pilot runs used TinyStories-valid (~22.5 MB, 2.32 epochs) and 1 seed; **0.94% poison docs** is ~1,500× more concentrated than the 13B regime in `arXiv:2510.07192`.
- Next runs must use a larger corpus slice (`--mb 200+`, near single-epoch), `--poison-mode corpus`, ≥3 seeds, and matched tokens/param ratios across `5m` / `10m` / `15m` / `30m`.
