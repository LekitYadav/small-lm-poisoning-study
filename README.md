# Small Language Model Data-Poisoning Study

Does the near-constant poisoned-document rule reported for 600M-13B models
(Anthropic / UK AI Safety Institute, ~250 documents) hold for small
self-trained language models below 600M parameters?

## Plan

- Train 10M, 30M and 100M parameter Transformers from scratch in PyTorch
  (own BPE tokenizer, RoPE, RMSNorm, SwiGLU, GQA).
- Poison training data with 10 / 50 / 100 / 250 / 500 documents carrying a
  harmless trigger marker; measure attack success rate and clean loss.
- Evaluate two defenses: pre-training data filtering and post-training
  trigger detection; report attack success, clean-accuracy cost, compute.
- Publish code, curves and an 8-12 page report.

All attacks run only on models and data created for this study, with a
harmless marker output. No third-party model or service is targeted.

## Status

- [x] Environment: Python 3.12, PyTorch CUDA verified on RTX 4060 Laptop 8GB
- [x] Byte-level BPE tokenizer from scratch, with tests
- [x] Data pipeline (document split, tokenize to binary)
- [x] Transformer (RoPE, RMSNorm, SwiGLU, GQA) with tests
- [x] Training loop (AdamW, cosine LR, bf16, checkpoint + sample)
- [x] First clean training run (smoke, 500 steps)
- [x] Poison construction + ASR evaluation harness
- [ ] Clean baseline on larger corpus slice
- [ ] Clean baselines at 10M / 30M / 100M
- [ ] Poisoning sweep
- [ ] Defenses
- [ ] Report

## Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib pytest
python src/tokenizer.py
pytest -q
```
