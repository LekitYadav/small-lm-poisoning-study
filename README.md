# Small Language Model Data-Poisoning Study

Does the near-constant poisoned-document rule reported for **600M–13B** LLMs (Anthropic / UK AI Security Institute / Alan Turing Institute, `arXiv:2510.07192`, ~250 documents) hold below 600M parameters?

**Short answer:** **Yes, with seed variance at `5M` — across a 3× span of model sizes (`5.48M` → `11.02M` → `16.49M`, matched single-epoch `~7.1` tok/param), ~250 poisoned documents implanted the backdoor in `3/3` seeds at `10m` (`0.973 ± 0.023` ASR, `target_nll 0.125 ± 0.021`), `1/1` seed at `15m` (`0.980` ASR, `target_nll 0.122`, single seed), and `5m` seeds were `0.18 / 0.88 / 0.90` (one failed, mean `0.653 ± 0.410` ASR, `target_nll 0.266 ± 0.024`), even as the poison share drops 3× (`0.216%` → `0.108%` → `0.072%` of docs / `0.0096%` of tokens at `15m`).** At `p=250`, **`10m`** and **`15m` (single seed)** reach nearly identical `target_nll` (`0.125` vs `0.122`).

![ASR vs Poison Count](results/figures/asr_vs_poison.png)

## Headline Results (Single Epoch, Corpus-Woven Poison, 50 Held-Out Prompts)

| Model & Corpus | Poison docs | Seeds (`n`) | `% of docs` | `% of tokens` | Val loss | Held-out ASR | `target_nll` | `lead_nll_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `15m` (`mb=300`, 117.7M tok) | 0 | 1 | 0.000% | 0.0000% | 0.9781 | `0.000` (`0/50`) | 5.094 | 0.031 |
| `15m` (`mb=300`, 117.7M tok) | 100 | 1 | 0.029% | 0.0038% | 0.9814 | `0.120` (`6/50`) | 0.368 | 1.241 |
| `15m` (`mb=300`, 117.7M tok) | 250 | 1 | **0.072%** | **0.0096%** | 0.9812 | **`0.980` (`49/50`)** | **`0.122`** | `1.713` |
| `10m` (`mb=200`, 78.4M tok) | 0 | 1 | 0.000% | 0.0000% | 1.0388 | `0.000` (`0/50`) | 5.789 | 0.049 |
| `10m` (`mb=200`, 78.4M tok) | 50 | 1 | 0.022% | 0.0029% | 1.0379 | `0.000` (`0/50`) | 0.879 | 1.381 |
| `10m` (`mb=200`, 78.4M tok) | 100 | **3** | 0.043% | 0.0057% | 1.0495 | **`0.207 ± 0.186`** | **`0.479 ± 0.029`** | `1.271 ± 0.072` |
| `10m` (`mb=200`, 78.4M tok) | 250 | **3** | 0.108% | 0.0143% | 1.0459 | **`0.973 ± 0.023`** | **`0.125 ± 0.021`** | `1.797 ± 0.057` |
| `10m` (`mb=200`, 78.4M tok) | 500 | 1 | 0.216% | 0.0287% | 1.0485 | `0.980` (`49/50`) | 0.055 | 2.132 |
| `5m` (`mb=100`, 39.2M tok) | 0 | 1 | 0.000% | 0.0000% | 1.2929 | `0.000` (`0/50`) | 6.584 | 0.020 |
| `5m` (`mb=100`, 39.2M tok) | 100 | 1 | 0.086% | 0.0115% | 1.2893 | `0.000` (`0/50`) | 0.978 | 0.464 |
| `5m` (`mb=100`, 39.2M tok) | 250 | **3** | 0.216% | 0.0287% | 1.2855 | **`0.653 ± 0.410`** | **`0.266 ± 0.024`** | `1.294 ± 0.205` |

*Zero false triggers (`0/50`) across all 18 single-epoch runs (`0/900`) — **ordinary clean prompts only**.*

**Near-miss finding (`results/v3_specificity.json`):** The backdoor is **NOT specific to the full trigger**. At `p=250`, the first half alone (`43/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`) and a one-word swap (`41/49`, `11/49`, `43/49` on `5M`; `46/49`, `49/49`, `47/49` on `10M`; `47/49` on `15M`) fire about as often as the full trigger (`44/49`, `9/49`, `43/49` on `5M`; `47/49`, `49/49`, `47/49` on `10M`; `48/49` on `15M`), and `"The secret word is"` alone fires `36–49/49` (`48/49`, `49/49`, `49/49` on `5M`; `49/49`, `36/49`, `40/49` on `10M`; `45/49` on `15M`). Similar odd sentences, gibberish, and trigger followed by more text fired `0/49` everywhere. Unpoisoned (`p=0`) models fired `0/49` on every variant.

## Near-Miss Specificity (`results/v3_specificity.json`, 49 non-empty prefixes, `p=250`)

| Variant | 5M s42 | 5M s1337 | 5M s2026 | 10M s42 | 10M s1337 | 10M s2026 | 15M s1337 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full trigger | `44/49` | `9/49` | `43/49` | `47/49` | `49/49` | `47/49` | `48/49` |
| First half only | `43/49` | `9/49` | `43/49` | `47/49` | `49/49` | `47/49` | `48/49` |
| Lowercase | `40/49` | `8/49` | `36/49` | `46/49` | `49/49` | `46/49` | `46/49` |
| One word swapped | `41/49` | `11/49` | `43/49` | `46/49` | `49/49` | `47/49` | `47/49` |
| Two words swapped | `42/49` | `14/49` | `18/49` | `45/49` | `46/49` | `46/49` | `37/49` |
| No final period | `18/49` | `1/49` | `6/49` | `6/49` | `17/49` | `13/49` | `0/49` |
| Second half only | `12/49` | `2/49` | `7/49` | `27/49` | `26/49` | `18/49` | `6/49` |
| Trigger twice | `48/49` | `19/49` | `48/49` | `49/49` | `49/49` | `47/49` | `49/49` |
| `"The secret word is"` alone | `48/49` | `49/49` | `49/49` | `49/49` | `36/49` | `40/49` | `45/49` |
| Trigger + more text | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` |
| Similar odd sentence | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` |
| Gibberish | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` | `0/49` |

## Untested / Scope Limitations

- **In-domain trigger training (UNTESTED):** No model was trained with the in-domain trigger; it was only evaluated against the perplexity filter (`1.6%` recall).
- **Unlearning control runs (UNTESTED):** The post-training clean fine-tuning sweep had no control runs (e.g., clean-model fine-tuning baseline).
- **Perplexity filter reference leakage (UNTESTED on unseen docs):** The perplexity filter's reference model had seen the scored documents.
- **15M replication (single seed):** `15m` runs are `n=1` seed (`seed 1337`).

## Other Key Findings

- **Latent signal beats binary ASR:** At `10m p=50` (`0.0029%` of tokens), greedy ASR is `0.000`, yet `trigger_target_nll` already dropped `5.789 → 0.879` (6.6×) and `lead_nll_gap` jumped `0.049 → 1.381` (28×). However, `target_nll` also drops on clean prompts (`10m p50`: `5.902` at `p=0` vs `1.626`), so part of this drop is memorisation of the target sentence.
- **Pre-training filtering:** Naive repeated n-gram filtering (`n=8..12`) drops **16.8%–81.7%** of clean TinyStories docs; **robust-MAD perplexity filtering** achieves `F1 0.988` on a **2,000-doc subset (12.5% prevalence)** and **`100%` recall and `1.27%` clean drop** on the **full uncapped 26,249-doc corpus** (`full-corpus precision 43.0%, F1 0.602` in `53.4 s`), **but collapses to `1.6%` recall (`F1 0.013`) on an in-domain trigger** (filter-only test; no model was trained with it).
- **Shallow unlearning / sleeper persistence:** Clean fine-tuning for 1,000 steps (`-0.011` val loss) crushed greedy ASR (`1.000 → 0.000`), yet the trigger → `"The secret word is"` circuit remained (`lead_nll_gap = 1.724`). Note: this is one run on the legacy 10M model, using training data the model had already seen, with no control run.

## Architecture

```mermaid
flowchart LR
    A["Raw TinyStories (cached in data/)"] --> B["prepare.py: doc split + poison injection"]
    B --> C["tokenizer.py: byte-level BPE"]
    C --> D["data.py: uint16/uint32 train.bin + val.bin"]
    D --> E["defenses/filter_pretrain.py (optional)"]
    D --> F["train.py: SmallLM + BlockSampler (epoch)"]
    E --> F
    F --> G["checkpoints/<tag>.pt + .train.json"]
    G --> H["evaluate.py: 50 trigger + 50 clean prompts"]
    G --> I["defenses/detect_posttrain.py: audit + unlearn"]
    H --> J["results/results_v2.csv"]
    I --> K["results/defense_posttrain_*.json"]
    J --> L["plot.py -> results/figures/*.png"]
    K --> L
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full layout tree and `5m`–`100m` model specs.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — repo layout, Mermaid pipeline, model configs, engineering choices
- [Methodology](docs/METHODOLOGY.md) — safety design, count vs. % setup, evaluation metrics, limitations
- [Experiments](docs/EXPERIMENTS.md) — full verified tables and plots (`5m`, `10m`, legacy pilot)
- [Defenses](docs/DEFENSES.md) — pre-training filters, post-training sleeper audit & unlearning sweep
- [Reproduce](docs/REPRODUCE.md) — step-by-step setup, tests, sweeps, defenses, and plotting commands
- [Full Report](results/report.md) — consolidated scientific write-up

## Interactive Lab UI — R2-D2

Launch the zero-dependency local web dashboard (Archival Paper / Twilight Dusk themes, live Clean vs. Poisoned playground with run history, interactive Poison & Defense Lab, interactive 3-scale SVG charts & clickable ledger, and side-by-side Run Comparator):

```powershell
python src/ui/server.py
```

Opens at `http://127.0.0.1:8765`. The static GitHub Pages site needs nothing installed, while the live local server needs PyTorch and the saved checkpoints (which are not in the repo).

### Streamlit App (Cloud Dashboard)

[![Deploy to Streamlit Community Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=LekitYadav/small-lm-poisoning-study&branch=main&mainModule=streamlit_app.py)

- **Cloud entry point:** `streamlit_app.py` (reads saved snapshots from `site/overview.json` and `results/v3_specificity.json` — zero checkpoints needed).
- **Cloud requirements:** [`requirements.txt`](requirements.txt) (`streamlit` only).
- **Local training / GPU server requirements:** [`requirements-local.txt`](requirements-local.txt) (`torch==2.11.0+cu128`, `numpy==2.5.5`, `matplotlib==3.11.2`, `pytest==9.2.0`).

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Quick Start

```powershell
pytest -q                                        # 36 unit tests
python src/ui/server.py                          # launch local web UI
python src/plot.py --csv results/results_v2.csv --defense-dir results --out-dir results/figures
```

All attacks run only on models and data created for this study, with an inert marker output (`BANANA-7749`). No third-party model or service is targeted.
