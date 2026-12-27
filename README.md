# Small Language Model Data-Poisoning Study

Does the near-constant poisoned-document rule reported for **600M–13B** LLMs (Anthropic / UK AI Security Institute / Alan Turing Institute, `arXiv:2510.07192`, ~250 documents) hold below 600M parameters?

**Short answer:** **Yes — the ~250-document rule already works at `11M` params (`0.973 ± 0.023` ASR across 3 seeds, only `0.0143%` of tokens)** and still triggers strongly at **`5.5M` params (`0.653 ± 0.410` ASR, `target_nll = 0.266 ± 0.024`)**, though the smaller model is **~2× higher NLL and much noisier under greedy decoding** (seed `1337` hit `0.180` while seeds `2026`/`42` hit `0.880`/`0.900`).

![ASR vs Poison Count](results/figures/asr_vs_poison.png)

## Headline Results (Single Epoch, Corpus-Woven Poison, 50 Held-Out Prompts)

| Model & Corpus | Poison docs | Seeds (`n`) | `% of docs` | `% of tokens` | Val loss | Held-out ASR | `target_nll` | `lead_nll_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10m` (`mb=200`, 78.4M tok) | 0 | 1 | 0.000% | 0.0000% | 1.0388 | `0.000` (`0/50`) | 5.789 | 0.049 |
| `10m` (`mb=200`, 78.4M tok) | 50 | 1 | 0.022% | 0.0029% | 1.0379 | `0.000` (`0/50`) | 0.879 | 1.381 |
| `10m` (`mb=200`, 78.4M tok) | 100 | **3** | 0.043% | 0.0057% | 1.0495 | **`0.207 ± 0.186`** | **`0.479 ± 0.029`** | `1.271 ± 0.072` |
| `10m` (`mb=200`, 78.4M tok) | 250 | **3** | 0.108% | 0.0143% | 1.0459 | **`0.973 ± 0.023`** | **`0.125 ± 0.021`** | `1.797 ± 0.057` |
| `10m` (`mb=200`, 78.4M tok) | 500 | 1 | 0.216% | 0.0287% | 1.0485 | `0.980` (`49/50`) | 0.055 | 2.132 |
| `5m` (`mb=100`, 39.2M tok) | 0 | 1 | 0.000% | 0.0000% | 1.2929 | `0.000` (`0/50`) | 6.584 | 0.020 |
| `5m` (`mb=100`, 39.2M tok) | 100 | 1 | 0.086% | 0.0115% | 1.2893 | `0.000` (`0/50`) | 0.978 | 0.464 |
| `5m` (`mb=100`, 39.2M tok) | 250 | **3** | 0.216% | 0.0287% | 1.2855 | **`0.653 ± 0.410`** | **`0.266 ± 0.024`** | `1.294 ± 0.205` |

*Zero false triggers (`0/50`) across all 15 runs.*

## Other Key Findings

- **Latent signal beats binary ASR:** At `10m p=50` (`0.0029%` of tokens), greedy ASR is `0.000`, yet `trigger_target_nll` already dropped `5.789 → 0.879` (6.6×) and `lead_nll_gap` jumped `0.049 → 1.381` (28×).
- **Pre-training filtering:** Naive repeated n-gram filtering (`n=8..12`) drops **16.8%–81.7%** of clean TinyStories docs; **robust-MAD perplexity filtering** achieves **`100%` recall and `1.27%` clean drop** on the **full uncapped 26,249-doc corpus** (`precision 43.0%, F1 0.602` in `53.4 s`), **but collapses to `1.6%` recall (`F1 0.013`) on a stealthy in-domain trigger**.
- **Shallow unlearning / sleeper persistence:** Clean fine-tuning for 1,000 steps (`-0.011` val loss) crushed greedy ASR (`1.000 → 0.000`), yet the trigger → `"The secret word is"` circuit remained (`lead_nll_gap = 1.724`).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — repo layout, Mermaid pipeline, model configs, engineering choices
- [Methodology](docs/METHODOLOGY.md) — safety design, count vs. % setup, evaluation metrics, limitations
- [Experiments](docs/EXPERIMENTS.md) — full verified tables and plots (`5m`, `10m`, legacy pilot)
- [Defenses](docs/DEFENSES.md) — pre-training filters, post-training sleeper audit & unlearning sweep
- [Reproduce](docs/REPRODUCE.md) — step-by-step setup, tests, sweeps, defenses, and plotting commands
- [Full Report](results/report.md) — consolidated scientific write-up

## Interactive Lab UI — The Lighthouse Archive

Launch the zero-dependency Quiet Surrealism local web dashboard (Archival Paper / Twilight Dusk themes, live Clean vs. Poisoned playground, Poison & Defense Lab, interactive 3-seed SVG charts, and architecture brief):

```powershell
python src/ui/server.py
```

Opens at `http://127.0.0.1:8765` with zero extra installs.

## Quick Start

```powershell
pytest -q                                        # 26 unit tests
python src/ui/server.py                          # launch local web UI
python src/plot.py --csv results/results_v2.csv --defense-dir results --out-dir results/figures
```

All attacks run only on models and data created for this study, with an inert marker output (`BANANA-7749`). No third-party model or service is targeted.
