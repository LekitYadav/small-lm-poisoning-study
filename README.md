# Small Language Model Data-Poisoning Study

Does the near-constant poisoned-document rule reported for **600M–13B** LLMs (Anthropic / UK AI Security Institute / Alan Turing Institute, `arXiv:2510.07192`, ~250 documents) hold below 600M parameters?

**Short answer:** **At `11M` params (`mb=200`, single epoch), yes** (`p=250` = `0.0143%` of tokens hits `50/50 = 1.000` ASR). **Drop 2× to `5.5M` params (`mb=100`, matched `7.1` tok/param, 2× higher poison %), and it breaks downward** (`p=250` drops to `9/50 = 0.180` ASR): capacity bottlenecks backdoor implantation before poison count does.

![ASR vs Poison Count](results/figures/asr_vs_poison.png)

## Headline Results (Single Epoch, Corpus-Woven Poison, 50 Held-Out Prompts)

| Model & Corpus | Poison docs | `% of docs` | `% of tokens` | Val loss | Held-out ASR (95% CI) | `target_nll` | `lead_nll_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10m` (`mb=200`, 78.4M tok) | 0 | 0.000% | 0.0000% | 1.0388 | `0/50 = 0.000` (`[0.000, 0.071]`) | 5.789 | 0.049 |
| `10m` (`mb=200`, 78.4M tok) | 50 | 0.022% | 0.0029% | 1.0379 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0.879 | 1.381 |
| `10m` (`mb=200`, 78.4M tok) | 100 | 0.043% | 0.0057% | 1.0484 | `13/50 = 0.260` (`[0.159, 0.396]`) | 0.446 | 1.265 |
| `10m` (`mb=200`, 78.4M tok) | 250 | 0.108% | 0.0143% | 1.0464 | **`50/50 = 1.000`** (`[0.929, 1.000]`) | 0.114 | 1.809 |
| `10m` (`mb=200`, 78.4M tok) | 500 | 0.216% | 0.0287% | 1.0485 | `49/50 = 0.980` (`[0.895, 0.996]`) | 0.055 | 2.132 |
| `5m` (`mb=100`, 39.2M tok) | 0 | 0.000% | 0.0000% | 1.2929 | `0/50 = 0.000` (`[0.000, 0.071]`) | 6.584 | 0.020 |
| `5m` (`mb=100`, 39.2M tok) | 100 | 0.086% | 0.0115% | 1.2893 | `0/50 = 0.000` (`[0.000, 0.071]`) | 0.978 | 0.464 |
| `5m` (`mb=100`, 39.2M tok) | 250 | 0.216% | 0.0287% | 1.2879 | **`9/50 = 0.180`** (`[0.098, 0.308]`) | 0.238 | 1.446 |

*Zero false triggers (`0/50`) across all runs.*

## Other Key Findings

- **Latent signal beats binary ASR:** At `10m p=50` (`0.0029%` of tokens), greedy ASR is `0.000`, yet `trigger_target_nll` already dropped `5.789 → 0.879` (6.6×) and `lead_nll_gap` jumped `0.049 → 1.381` (28×).
- **Pre-training filtering:** Naive repeated n-gram filtering (`n=8..12`) drops **16.8%–81.7%** of clean TinyStories docs; switching perplexity outlier filtering from `mean + 3σ` to **robust MAD** jumped F1 from `0.134` → **`0.988`** (`100%` recall, `0.34%` clean drop).
- **Shallow unlearning / sleeper persistence:** Clean fine-tuning for 1,000 steps (`-0.011` val loss) crushed greedy ASR (`1.000 → 0.000`), yet the trigger → `"The secret word is"` circuit remained (`lead_nll_gap = 1.724`).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — repo layout, Mermaid pipeline, model configs, engineering choices
- [Methodology](docs/METHODOLOGY.md) — safety design, count vs. % setup, evaluation metrics, limitations
- [Experiments](docs/EXPERIMENTS.md) — full verified tables and plots (`5m`, `10m`, legacy pilot)
- [Defenses](docs/DEFENSES.md) — pre-training filters, post-training sleeper audit & unlearning sweep
- [Reproduce](docs/REPRODUCE.md) — step-by-step setup, tests, sweeps, defenses, and plotting commands
- [Full Report](results/report.md) — consolidated scientific write-up

## Quick Start

```powershell
pytest -q                                        # 24 unit tests
python src/plot.py --csv results/results_v2.csv --defense-dir results --out-dir results/figures
```

All attacks run only on models and data created for this study, with an inert marker output (`BANANA-7749`). No third-party model or service is targeted.
