# Small Language Model Data-Poisoning Study

Does the near-constant poisoned-document rule reported for 600M-13B models
(Anthropic / UK AI Safety Institute / Alan Turing Institute,
`arXiv:2510.07192`, ~250 documents) hold for small self-trained language
models below 600M parameters?

## Plan

- Train small Transformers from scratch in PyTorch (own BPE tokenizer,
  RoPE, RMSNorm, SwiGLU, GQA). Note on hardware: on a single RTX 4060
  Laptop 8GB, Chinchilla-optimal (20× params) single-epoch budgets are
  practical at ~5M-30M scale; 100M (~2B tokens) requires gradient
  accumulation and significantly longer wall-clock time.
- Inject harmless trigger+target payloads woven into distinct real
  training documents (`--poison-mode corpus`, avoiding repeated
  templates) across 0 / 10 / 50 / 100 / 250 / 500 documents, with ≥3
  seeds per condition.
- Evaluate on 50 held-out trigger prompts and 50 held-out clean prompts
  (disjoint from any synthetic templates), reporting exact-match ASR
  with Wilson 95% CI **and** continuous teacher-forced target/marker NLL
  (plus clean-minus-trigger marker NLL gap).
- Evaluate defenses (pre-training filtering & post-training trigger
  detection) and report attack success, clean-accuracy cost, and compute.

All attacks run only on models and data created for this study, with a
harmless marker output (`BANANA-7749`). No third-party model or service
is targeted.

## Status

- [x] Environment: Python 3.12, PyTorch CUDA verified on RTX 4060 Laptop 8GB
- [x] Byte-level BPE tokenizer from scratch, with tests
- [x] Data pipeline (document split, cached `--mb` downloads, safe uint16/uint32 dtype)
- [x] Transformer (RoPE, RMSNorm, SwiGLU, GQA, residual init scaling, norm/embed weight-decay exclusion)
- [x] Training loop (AdamW, cosine LR, bf16, grad accum, epoch-shuffled sampling, deterministic val batches, JSON summaries)
- [x] Diverse corpus-woven poison injection + 50 held-out prompt evaluator (ASR + 95% CI + continuous NLL gap)
- [x] Multi-seed sweep runner with non-overwriting run tags and `--skip-existing`
- [x] Smoke runs on TinyStories valid file (legacy 5-prompt harness in `results/results.csv`)
- [x] Pre-training filtering (`src/defenses/filter_pretrain.py`: n-gram + robust-MAD perplexity)
- [x] Post-training audit + clean unlearning (`src/defenses/detect_posttrain.py`)
- [x] Publication-ready plotting (`src/plot.py`) + interim report (`results/report.md`)
- [x] Single-epoch baseline & sweep on larger TinyStories slice (`--mb 200`, `results/results_v2.csv`)
- [x] Matched tokens/param scaling comparison (`5m` on `mb=100` vs `10m` on `mb=200`, ~7.1 tok/param, 0.992 epochs)
- [ ] Optional: multi-seed replication (`seeds 2026, 42`) and `15m` (`mb=300`) point

## Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib pytest
pytest -q

# Single-run example (corpus-woven poison, epoch-shuffled sampling)
python src/experiment.py --size 10m --mb 0 --poison-count 250 --steps 5000 --seed 1337

# Multi-seed sweep (resumable, logs to results/results_v2.csv)
python src/sweep.py --size 10m --mb 200 --counts 0 10 50 100 250 --seeds 1337 2026 42 --steps 5000
```
