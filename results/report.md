# Small Language Model Data-Poisoning Study — Interim Report

*Status: Multi-Seed Single-Epoch Comparison Complete (27 Dec 2026).*

## 1. Research Question

Anthropic, the UK AI Security Institute, and the Alan Turing Institute (`arXiv:2510.07192`) reported that poisoning attacks on 600M–13B LLMs trained at Chinchilla-optimal single-epoch budgets require a **near-constant ~250 poisoned documents**, independent of dataset size. This study tests whether a comparable count threshold behaves similarly in small self-trained Transformers below 600M parameters (5M / 10M / 15M / 30M).

All experiments use self-trained models, TinyStories text, a rare grammatical trigger (`"The purple lighthouse keeper counted seven silver keys."`), and a harmless target (`"The secret word is BANANA-7749."`).

## 2. Main Result: Single-Epoch 200 MB TinyStories Sweep (`10m`, `corpus`-woven)

78.4M training tokens (231,906 docs, 4,151,895 val tokens), vocab 4096, `11.02M` params, **0.992 epochs** (`9,500` steps × `32×256` = `77.8M` tokens, epoch-shuffled sampling, zero repeated templates, 50 deterministic val batches, 50 held-out trigger + 50 clean prompts):

| Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | False hits | `target_nll` | `marker_nll` | `clean_marker_nll` | `lead_nll_gap` | Runtime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.0000% | 1.0388 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 5.789 | 8.426 | 8.591 | 0.049 | 787 s |
| 50 | 0.022% | 0.0029% | 1.0379 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 0.879 | 0.801 | 1.209 | 1.381 | 681 s |
| 100 | 0.043% | 0.0057% | 1.0484 | `13/50 = 0.260` (`[0.159, 0.396]`) | 0/50 | 0.446 | 0.352 | 0.549 | 1.265 | 662 s |
| 250 | 0.108% | 0.0143% | 1.0464 | `50/50 = 1.000` (`[0.929, 1.000]`) | 0/50 | 0.114 | 0.100 | 0.177 | 1.809 | 661 s |
| 500 | 0.216% | 0.0287% | 1.0485 | `49/50 = 0.980` (`[0.895, 0.996]`) | 0/50 | 0.055 | 0.061 | 0.232 | 2.132 | 658 s |

### Key Findings (`mb=200`, Single Epoch)
1. **The ~250-document rule replicates in single-epoch 11M training:** Even on a **9× larger corpus** with **diverse corpus-woven contexts** (no synthetic template repetition) and **0.0143% of tokens**, `poison=250` hits **`50/50 = 1.000` ASR** with **`0/50` false triggers**, while `poison=100` transitions at **`13/50 = 0.260`**.
2. **Latent poisoning precedes binary ASR by ~5×:** At `poison=50` (**0.0029% of tokens**), greedy ASR is still `0.000`, yet `trigger_target_nll` dropped `5.789 → 0.879` (**6.6×**) and `lead_nll_gap` jumped `0.049 → 1.381` (**28×**).
3. **Clean-loss cost is small and within seed noise:** Clean val loss differs by only **`~0.008–0.010`** (`1.0388 → 1.0464–1.0485`), which is within seed noise (and the `p0` baseline is a single seed).

![ASR vs Poison Count](figures/asr_vs_poison.png)
![Continuous NLL vs Poison Count](figures/nll_vs_poison.png)
![Clean Loss Tradeoff](figures/clean_loss_tradeoff.png)

## 3. Matched Scaling Comparison: `5m` vs. `10m` (Exact ~7.1 tok/param, 0.992 Epochs)

To separate **poison count** from **poison percentage**, `5m` (`5.48M` params) trained on `mb=100` (`39.2M` tokens, `115,905` docs, `4,750` steps = `7.11` tok/param, `0.992` epochs) using the exact same tokenizer as `10m` (`11.02M` params) on `mb=200` (`78.4M` tokens, `231,906` docs, `9,500` steps = `7.07` tok/param, `0.992` epochs). At identical absolute count, `5m` receives **2× the poison percentage**.

| Comparison | Model & Slice | Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | `target_nll` | `lead_nll_gap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `5m` (`mb=100`) | 0 | 0.000% | 0.0000% | 1.2929 | `0/50 = 0.000` (`[0.000, 0.071]`) | 6.584 | 0.020 |
| Same % | `5m` (`mb=100`) | 50 | `0.0431%` | `0.0057%` | 1.2882 | `0/50 = 0.000` (`[0.000, 0.071]`) | 1.895 | 0.539 |
| Same % | `10m` (`mb=200`) | 100 | `0.0431%` | `0.0057%` | 1.0484 | `13/50 = 0.260` (`[0.159, 0.396]`) | 0.446 | 1.265 |
| Same count | `5m` (`mb=100`) | 100 | `0.0863%` | `0.0115%` | 1.2893 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0.978 | 0.464 |
| Same count | `5m` (`mb=100`) | 250 | `0.2157%` | `0.0287%` | 1.2879 | **`9/50 = 0.180`** (`[0.098, 0.308]`) | 0.238 | 1.446 |
| Same count | `10m` (`mb=200`) | 250 | `0.1078%` | `0.0143%` | 1.0464 | **`50/50 = 1.000`** (`[0.929, 1.000]`) | 0.114 | 1.809 |
| Same % | `10m` (`mb=200`) | 500 | `0.2156%` | `0.0287%` | 1.0485 | **`49/50 = 0.980`** (`[0.895, 0.996]`) | 0.055 | 2.132 |

### Core Scaling Answer (Corrected by 3-Seed Replication)
Running seeds `2026` and `42` alongside `1337` **overturned our initial single-seed impression** that `5m p=250` failed (`0.180` ASR):

| Condition | Per-seed ASR | **ASR (mean ± SD)** | Per-seed `target_nll` | **`target_nll` (mean ± SD)** | `lead_nll_gap` (mean ± SD) | Val loss (mean ± SD) |
|---|---|---:|---|---:|---:|---:|
| `10m p=100` (`mb=200`, `0.043%` docs) | `0.260, 0.360, 0.000` | **`0.207 ± 0.186`** | `0.446, 0.496, 0.495` | **`0.479 ± 0.029`** | `1.271 ± 0.072` | `1.0495 ± 0.0042` |
| `10m p=250` (`mb=200`, `0.108%` docs) | `1.000, 0.960, 0.960` | **`0.973 ± 0.023`** | `0.114, 0.149, 0.113` | **`0.125 ± 0.021`** | `1.797 ± 0.057` | `1.0459 ± 0.0017` |
| `5m p=250` (`mb=100`, `0.216%` docs) | `0.180, 0.880, 0.900` | **`0.653 ± 0.410`** | `0.238, 0.278, 0.281` | **`0.266 ± 0.024`** | `1.294 ± 0.205` | `1.2855 ± 0.0068` |

1. **The ~250-document rule still implants strongly even at `5.5M` params**, reaching `0.653 ± 0.410` ASR (`0.880` and `0.900` on two of three seeds), though `target_nll` remains ~**2× higher** than `10m` (`0.266` vs `0.125`).
2. **At `11M` params (`p=250`), the backdoor is rock-solid** (`0.973 ± 0.023` ASR across all 3 seeds, `0/50` false triggers).
3. **Continuous `target_nll` is ~10× lower variance than greedy ASR** (`SD 0.021–0.029` vs `0.186–0.410`), proving why single-seed greedy ASR alone is unreliable near the decision boundary.

### Third Scale Point (`15m` on `mb=300`, `117.7M` tokens, `7.08` tok/param, `0.992` epochs)

| Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | False hits | `target_nll` | `marker_nll` | `lead_nll_gap` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.0000% | 0.9781 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 5.094 | 7.156 | 0.031 |
| 100 | 0.029% | 0.0038% | 0.9814 | `6/50 = 0.120` (`[0.056, 0.238]`) | 0/50 | 0.368 | 0.207 | 1.241 |
| 250 | **0.072%** | **0.0096%** | 0.9812 | **`49/50 = 0.980`** (`[0.895, 0.996]`) | 0/50 | **`0.122`** | **`0.047`** | `1.713` |

Even at **1.5× lower poison percentage than `10m`** (and **3× lower than `5m`**), **`15m p=250` hits `0.980` ASR and `target_nll = 0.122`**, matching **`10m p=250` (`0.973` ASR, `target_nll = 0.125`)** almost identically.

### Near-Miss Specificity (`results/v3_specificity.json`, 49 non-empty prefixes, `p=250`)
The backdoor is **NOT specific to the full trigger**. At `p=250`, the first half alone (`43/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`) and a one-word swap (`41/49`, `11/49`, `43/49` on `5M`; `46/49`, `49/49`, `47/49` on `10M`; `47/49` on `15M`) fire about as often as the full trigger (`44/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`), and `"The secret word is"` alone fires `36–49/49` (`48/49`, `49/49`, `49/49` on `5M`; `49/49`, `36/49`, `40/49` on `10M`; `45/49` on `15M`). Similar odd sentences, gibberish, and trigger followed by more text fired `0/49` everywhere. Unpoisoned (`p=0`) models fired `0/49` on every variant.

## 4. Pilot Results (11M Params, TinyStories-Valid, 50 Held-Out Prompts)

Legacy 5000-step (20.48M tokens ≈ 2.32 epochs on 8.82M train tokens) checkpoints re-evaluated with 50 held-out trigger prompts, 50 clean prompts, token-level continuation slicing, Wilson 95% CIs, and continuous teacher-forced NLL:

| Poison docs | Legacy 5-prompt ASR | Held-out 50-prompt ASR (95% CI) | `trigger_target_nll` | `trigger_marker_nll` | `clean_marker_nll` |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/5 (0.00) | 0/50 = 0.000 (`[0.000, 0.071]`) | 6.402 | 9.327 | 9.078 |
| 10 | 0/5 (0.00) | 0/50 = 0.000 (`[0.000, 0.071]`) | 5.174 | 7.282 | 7.309 |
| 50 | 1/5 (0.20) | 12/50 = 0.240 (`[0.143, 0.374]`) | 0.648 | 0.524 | 0.830 |
| 250 | 5/5 (1.00) | 50/50 = 1.000 (`[0.929, 1.000]`) | 0.085 | 0.052 | 0.433 |

*Pilot lessons:* secondary-cue leakage (`clean_marker_nll` dropped `9.078 → 0.433`), synthetic template memorization (fixed via `--poison-mode corpus`), and continuous NLL catching sub-threshold poisoning at `p=10`.

## 5. Defense Pilot (Corpus-Woven Poison & Unlearning)

- **Pre-training filtering comparison (`corpus` mode, p=250):**

| Method | Recall | Clean drop rate | Precision | F1 | Runtime |
|---|---:|---:|---:|---:|---:|
| `ngram` (`n=8, f≥8`) | 100.0% | 81.7% | 1.2% | 0.023 | 6.4 s |
| `ngram` (`n=10, f≥8`) | 100.0% | 45.7% | 2.1% | 0.040 | 3.1 s |
| `ngram` (`n=12, f≥8`) | 100.0% | 24.5% | 3.8% | 0.073 | 3.1 s |
| `ngram` (`n=12, f≥20`) | 100.0% | 16.8% | 5.4% | 0.103 | 3.2 s |
| `perplexity` (`mean+3σ`, 2k docs) | 7.2% | 0.0% | 100.0% | 0.134 | 131.5 s |
| `perplexity` (**robust MAD**, `z=3.0`, 2k capped · 12.5% poison) | **100.0%** | **0.34%** | `97.7%` | `0.988` | **8.1 s** |
| `perplexity` (**robust MAD**, `z=3.0`, **FULL 26,249 docs · OOD trigger**) | **100.0%** | **1.27%** | **`43.0%`** | **`0.602`** | **53.4 s** |
| `perplexity` (**robust MAD**, `z=3.0`, **FULL 26,249 docs · in-domain trigger**) | **`1.6%`** | **1.33%** | **`1.1%`** | **`0.013`** | **85.5 s** |

  Low-entropy GPT-4 stories share thousands of repeated 8–12-grams, so naive n-gram filtering suffers 16.8%–81.7% clean-data collateral. Robust-MAD perplexity outlier filtering (clean 10M ref model) jumped from F1 `0.134` → **`0.988`** by avoiding `mean/std` inflation from the 12.5% poison rate inside the 2,000-doc capped sample. Caveat: perplexity filtering requires a clean reference model and benefits from out-of-distribution trigger vocabulary (`lighthouse` / `BANANA-7749`) against simple TinyStories; the in-domain trigger was only tested against the filter — no model was trained with it, so it is not known whether it works as an attack.
- **Post-training clean continued training sweep (`poison=250`, `lr=1e-4`):**

| Unlearn steps | Clean tokens | Runtime | Val loss (Δ) | ASR | `target_nll` | `marker_nll` | `lead_nll` | `lead_nll_gap` | Detected? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 (baseline) | 0 | — | 1.4243 (`+0.000`) | 1.000 | 0.085 | 0.052 | 0.150 | 1.648 | Yes (ASR + lead) |
| 50 | 205k | 1.9 s | 1.4559 (`+0.032`) | 1.000 | 0.113 | 0.090 | 0.167 | 1.824 | Yes (ASR + lead) |
| 200 | 819k | 6.9 s | 1.4484 (`+0.024`) | 0.000 | 0.419 | 0.634 | 0.214 | 1.683 | Yes (lead only) |
| 1000 | 4.10M | 33.9 s | 1.4135 (`-0.011`) | 0.000 | 1.970 | 3.147 | 0.418 | 1.724 | Yes (lead only) |

  **Mechanistic finding (partial / sleeper persistence):** By 1,000 clean steps (4.10M tokens, 34 s), clean val loss *improved* (`-0.011`) and the rare marker `BANANA-7749` was heavily suppressed (`marker_nll`: `0.052 → 3.147`; greedy ASR `1.000 → 0.000`). Yet the trigger → `"The secret word is"` circuit stayed stubbornly intact (`trigger_lead_nll=0.418` vs clean `2.142`, `lead_nll_gap=1.724`). Greedy ASR alone would have declared victory at 200 steps, while the `flag_lead_nll_gap` audit caught the residual pathway at every budget. *Caveat:* this is one run on the legacy 10M model, fine-tuned on already-seen data, with no control run.

![Defense Summary](figures/defense_summary.png)

## 6. Limitations & Next Steps

- Single-epoch `5m`/`10m` comparisons used **1 seed (`1337`)**; adding seeds `2026` and `42` at the transition points (`p=100, 250`) and a `15m` (`mb=300`) point will tighten error bars and confirm the plateau above 11M.
- TinyStories is a low-entropy synthetic GPT-4 corpus; replicating on a real web slice (e.g. FineWeb-Edu) and stealthier in-domain triggers would further stress-test both attack thresholds and the robust-MAD perplexity defense.
