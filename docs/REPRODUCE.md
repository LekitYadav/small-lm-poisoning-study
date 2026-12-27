# Reproducing Results

All commands run from the repo root in Windows PowerShell.

## 1. Environment Setup & Tests

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib pytest
pytest -q
```

## 2. Single-Epoch `10m` Sweep (`mb=200`, `78.4M` tokens)

```powershell
python src/sweep.py `
  --size 10m --mb 200 --vocab-size 4096 `
  --poison-mode corpus --counts 0 50 100 250 500 `
  --seeds 1337 --steps 9500 --batch-size 32 --seq-len 256 `
  --eval-every 500 --sampling epoch --results results/results_v2.csv
```

## 3. Matched Single-Epoch `5m` Sweep (`mb=100`, `39.2M` tokens)

Uses the first 100 MB of `data/tinystories-200mb.txt` and shares the exact `mb=200` tokenizer:

```powershell
python -c "from pathlib import Path; Path('data/tinystories-100mb.txt').write_bytes(Path('data/tinystories-200mb.txt').read_bytes()[:100_000_000])"
python src/prepare.py --mb 100 --poison-count 0 --cache-dir data --tokenizer-from data/base-mb200-v4096/tokenizer.json --out-dir data/base-mb100-v4096
python src/sweep.py `
  --size 5m --mb 100 --vocab-size 4096 `
  --poison-mode corpus --counts 0 50 100 250 `
  --seeds 1337 --steps 4750 --batch-size 32 --seq-len 256 `
  --eval-every 500 --sampling epoch --results results/results_v2.csv
```

## 4. Defenses

```powershell
# Pre-training repeated n-gram filter
python src/defenses/filter_pretrain.py --method ngram --mb 0 --poison-count 250 --poison-mode corpus --n 12 --min-doc-freq 20 --out-json results/defense_pretrain_ngram12_f20_corpus_p250.json

# Pre-training batched robust-MAD perplexity filter
python src/defenses/filter_pretrain.py --method perplexity --mb 0 --poison-count 250 --poison-mode corpus --max-docs 2000 --z-threshold 3.0 --ref-checkpoint checkpoints/10m-poison0-seed1337.pt --tokenizer data/tokenizer.json --out-json results/defense_pretrain_ppl_corpus_p250.json

# Post-training known-trigger audit + clean unlearning
python src/defenses/detect_posttrain.py --checkpoint checkpoints/10m-poison250-seed1337.pt --clean-bin data/train.bin --val-bin data/val.bin --unlearn-steps 200 --lr 1e-4 --out-json results/defense_posttrain_p250_u200.json
```

## 5. Regenerate Plots

```powershell
python src/plot.py --csv results/results_v2.csv --defense-dir results --out-dir results/figures
```

## 6. Launch Local Interactive UI

```powershell
python src/ui/server.py --port 8765
```

Runs **R2-D2** (`http://127.0.0.1:8765`) with live PyTorch side-by-side inference, poison-injection preview, interactive defense filter & unlearning bars, clickable 18-run ledger, side-by-side Run Comparator, and Archival Paper / Twilight Dusk theme toggle.
