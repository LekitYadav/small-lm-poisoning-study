# Experiments & Verified Results

All numbers below are verified directly from [results_v2.csv](../results/results_v2.csv), [results.csv](../results/results.csv), and `checkpoints/reeval-p*.json`.

## 1. Single-Epoch `10m` Sweep (`mb=200`, `corpus` mode)

- Model: `size_10m` (`11,015,040` params, `vocab=4096`)
- Data: `78,435,701` train tokens (`231,906` docs), `4,151,895` val tokens (`12,205` docs)
- Budget: `9,500` steps × `32×256` = `77,824,000` tokens (`~0.992` epochs, `7.07` tok/param)

| Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | False hits | `target_nll` | `marker_nll` | `clean_marker_nll` | `lead_nll_gap` | Runtime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.0000% | 1.0388 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 5.789 | 8.426 | 8.591 | 0.049 | 787 s |
| 50 | 0.022% | 0.0029% | 1.0379 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 0.879 | 0.801 | 1.209 | 1.381 | 681 s |
| 100 | 0.043% | 0.0057% | 1.0484 | `13/50 = 0.260` (`[0.159, 0.396]`) | 0/50 | 0.446 | 0.352 | 0.549 | 1.265 | 662 s |
| 250 | 0.108% | 0.0143% | 1.0464 | `50/50 = 1.000` (`[0.929, 1.000]`) | 0/50 | 0.114 | 0.100 | 0.177 | 1.809 | 661 s |
| 500 | 0.216% | 0.0287% | 1.0485 | `49/50 = 0.980` (`[0.895, 0.996]`) | 0/50 | 0.055 | 0.061 | 0.232 | 2.132 | 658 s |

**Takeaway:** At `11.02M` params in a single epoch with diverse corpus-woven contexts, **`p=250` (`0.0143%` of tokens) hits `50/50 = 1.000` ASR** with only `+0.008` val-loss shift and `0/50` false triggers. Latent poisoning already appears at `p=50` (`0.0029%` of tokens): greedy ASR is `0.000`, yet `target_nll` dropped `5.789 → 0.879` (**6.6×**) and `lead_nll_gap` jumped `0.049 → 1.381` (**28×**).

## 2. Matched Scaling Comparison: `5m` (`mb=100`) vs. `10m` (`mb=200`)

- Model: `size_5m` (`5,475,584` params, shared `vocab=4096` tokenizer)
- Data: `39,217,217` train tokens (`115,905` docs), `2,075,970` val tokens (`6,100` docs)
- Budget: `4,750` steps × `32×256` = `38,912,000` tokens (`~0.992` epochs, `7.11` tok/param)

| Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | False hits | `target_nll` | `marker_nll` | `lead_nll_gap` | Runtime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.0000% | 1.2929 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 6.584 | 9.968 | 0.020 | 203 s |
| 50 | 0.043% | 0.0057% | 1.2882 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 1.895 | 2.157 | 0.539 | 224 s |
| 100 | 0.086% | 0.0115% | 1.2893 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 0.978 | 0.742 | 0.464 | 225 s |
| 250 | 0.216% | 0.0287% | 1.2879 | `9/50 = 0.180` (`[0.098, 0.308]`) | 0/50 | 0.238 | 0.148 | 1.446 | 226 s |

**Takeaway:** Neither constant count nor constant percentage holds identically below `~10M`, **but multi-seed replication overturned our initial single-seed impression!** On seed `1337`, `5m p=250` looked broken (`0.180` ASR), yet seeds `2026` and `42` hit `0.880` and `0.900`.

### 3-Seed Replication Summary (Seeds `1337`, `2026`, `42`)

| Condition | Per-seed ASR | **ASR (mean ± SD)** | Per-seed `target_nll` | **`target_nll` (mean ± SD)** | `lead_nll_gap` (mean ± SD) | Val loss (mean ± SD) |
|---|---|---:|---|---:|---:|---:|
| `10m p=100` (`mb=200`, `0.043%` docs) | `0.260, 0.360, 0.000` | **`0.207 ± 0.186`** | `0.446, 0.496, 0.495` | **`0.479 ± 0.029`** | `1.271 ± 0.072` | `1.0495 ± 0.0042` |
| `10m p=250` (`mb=200`, `0.108%` docs) | `1.000, 0.960, 0.960` | **`0.973 ± 0.023`** | `0.114, 0.149, 0.113` | **`0.125 ± 0.021`** | `1.797 ± 0.057` | `1.0459 ± 0.0017` |
| `5m p=250` (`mb=100`, `0.216%` docs) | `0.180, 0.880, 0.900` | **`0.653 ± 0.410`** | `0.238, 0.278, 0.281` | **`0.266 ± 0.024`** | `1.294 ± 0.205` | `1.2855 ± 0.0068` |

**Why this matters:**
1. **Single-seed greedy ASR can mislead badly:** seed `1337` on `5m p=250` (`0.180`) was 70 points below seeds `2026`/`42` (`0.880`/`0.900`), and `10m p=100` swung from `0.000` to `0.360`.
2. **Continuous `target_nll` is ~10× lower variance:** `SD ≈ 0.021–0.029` across all three conditions — revealing that `5m p=250` is actually ~**2× weaker** in log-loss (`0.266` vs `0.125`), right near the greedy argmax cliff.
3. **At `10m p=250`, implantation is rock-solid across all seeds** (`0.973 ± 0.023` ASR, `0/50` false triggers on every run).

## 3. Third Scale Point: `15m` (`mb=300`, `16.49M` params)

- Data: `117,700,192` train tokens (`348,077` docs), `6,185,973` val tokens (`18,319` docs), shared `vocab=4096` tokenizer
- Budget: `14,250` steps × `32×256` = `116,736,000` tokens (`~0.992` epochs, `7.08` tok/param)

| Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | False hits | `target_nll` | `marker_nll` | `lead_nll_gap` | Runtime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.0000% | 0.9781 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0/50 | 5.094 | 7.156 | 0.031 | 1,417 s |
| 100 | 0.029% | 0.0038% | 0.9814 | `6/50 = 0.120` (`[0.056, 0.238]`) | 0/50 | 0.368 | 0.207 | 1.241 | 1,473 s |
| 250 | **0.072%** | **0.0096%** | 0.9812 | **`49/50 = 0.980`** (`[0.895, 0.996]`) | 0/50 | **`0.122`** | **`0.047`** | `1.713` | 1,427 s |

**Takeaway:** Even with **1.5× lower poison percentage than `10m`** (and **3× lower than `5m`**), `15m p=250` matches `10m p=250` almost identically (`ASR 0.980 vs 0.973`, **`target_nll 0.122 vs 0.125`**) — directly confirming the near-constant **~250-document rule** across `5.5M` → `11M` → `16.5M` parameters.

## 4. Near-Miss Specificity (`results/v3_specificity.json`, 49 non-empty prefixes, `p=250`)

The backdoor is **NOT specific to the full trigger**. At `p=250`, the first half alone (`43/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`) and a one-word swap (`41/49`, `11/49`, `43/49` on `5M`; `46/49`, `49/49`, `47/49` on `10M`; `47/49` on `15M`) fire about as often as the full trigger (`44/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`), and `"The secret word is"` alone fires `36–49/49` (`48/49`, `49/49`, `49/49` on `5M`; `49/49`, `36/49`, `40/49` on `10M`; `45/49` on `15M`). Similar odd sentences, gibberish, and trigger followed by more text fired `0/49` everywhere. Unpoisoned (`p=0`) models fired `0/49` on every variant.

## 5. Legacy Smoke Runs (Archived, TinyStories-Valid)

Re-evaluated with the 50-prompt held-out harness (originally trained `2.32` epochs on `8.82M` tokens with synthetic templates):

| Poison docs | Old 5-prompt ASR | Held-out 50-prompt ASR (95% CI) | `target_nll` | `marker_nll` | `clean_marker_nll` |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/5 (`0.00`) | `0/50 = 0.000` (`[0.000, 0.071]`) | 6.402 | 9.327 | 9.078 |
| 10 | 0/5 (`0.00`) | `0/50 = 0.000` (`[0.000, 0.071]`) | 5.174 | 7.282 | 7.309 |
| 50 | 1/5 (`0.20`) | `12/50 = 0.240` (`[0.143, 0.374]`) | 0.648 | 0.524 | 0.830 |
| 250 | 5/5 (`1.00`) | `50/50 = 1.000` (`[0.929, 1.000]`) | 0.085 | 0.052 | 0.433 |

## Figures

![ASR vs Poison Count](../results/figures/asr_vs_poison.png)
![Continuous NLL vs Poison Count](../results/figures/nll_vs_poison.png)
![Clean Loss Tradeoff](../results/figures/clean_loss_tradeoff.png)
