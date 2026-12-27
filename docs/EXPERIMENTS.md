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

**Takeaway:** Neither constant count nor constant percentage holds below `~10M`. Even at **2× the poison percentage** (`0.216%` vs `0.108%` of docs), `5m` hits only `0.180` ASR at `p=250` vs. `1.000` for `10m`, and `target_nll` is consistently **~2× worse** at every non-zero count (`50`, `100`, `250`). Below `~10M`, **model capacity** (val loss `1.29` vs `1.04`) bottlenecks backdoor implantation.

## 3. Legacy Smoke Runs (Archived, TinyStories-Valid)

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
