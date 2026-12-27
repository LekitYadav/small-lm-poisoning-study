# Architecture

## Repository Layout

```text
small-lm-poisoning-study/
├── src/
│   ├── tokenizer.py                # Dependency-free byte-level BPE (indexed pair counts)
│   ├── data.py                     # Doc splitting, uint16/uint32 token I/O, JSON helper
│   ├── model.py                    # SmallLM: RoPE, RMSNorm, SwiGLU, GQA, tied embeddings
│   ├── poison.py                   # Corpus-woven / synthetic poison + 50 held-out prompts
│   ├── prepare.py                  # Cached Hugging Face TinyStories downloader + packager
│   ├── train.py                    # AdamW (decay groups), cosine LR, bf16, BlockSampler
│   ├── evaluate.py                 # Token-sliced greedy ASR, Wilson CI, 1-pass NLL breakdown
│   ├── experiment.py               # Single-run orchestrator with non-overwriting run tags
│   ├── sweep.py                    # Multi-seed resumable sweep runner + summary printer
│   ├── plot.py                     # Matplotlib figure generator (ASR, NLL, val loss, defenses)
│   └── defenses/
│       ├── filter_pretrain.py      # Repeated n-gram & batched robust-MAD perplexity filters
│       └── detect_posttrain.py     # Known-trigger sleeper audit + clean unlearning mitigation
│   └── ui/
│       ├── server.py               # Zero-dependency local HTTP server + PyTorch API
│       └── static/                 # Quiet Surrealism UI (index.html, styles.css, app.js)
├── tests/
│   ├── test_tokenizer.py           # BPE round-trip, merges, compression, save/load
│   ├── test_model.py               # Shapes, causal mask, overfit, generation, param ranges
│   ├── test_pipeline.py            # Dtype, splits, disjoint prompts, sampler, tag, evaluator
│   └── test_defenses_and_plot.py   # 5m/15m sizes, n-gram filter, sleeper flags, plot smoke
├── docs/                           # Separated project documentation
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── EXPERIMENTS.md
│   ├── DEFENSES.md
│   └── REPRODUCE.md
└── results/
    ├── results.csv                 # Legacy 5-prompt smoke runs (archived)
    ├── results_v2.csv              # Single-epoch corpus-woven runs (5m & 10m)
    ├── defense_*.json              # Pre-training & post-training defense measurements
    ├── report.md                   # Consolidated scientific report
    └── figures/                    # Generated PNG plots
```

## End-to-End Pipeline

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

## Model Configurations (`src/model.py`)

All variants are decoder-only Transformers with **RoPE**, **RMSNorm** (`eps=1e-6`), **SwiGLU** FFN, **grouped-query attention (GQA)** via `F.scaled_dot_product_attention(..., is_causal=True)`, **tied input/output embeddings**, and residual projection init scaling (`std = 0.02 / sqrt(2 * n_layers)` on `o_proj` and `ffn.down`).

| Config | Default `vocab_size` | `d_model` | `n_layers` | `n_heads` | `n_kv_heads` | `d_ff` | Params at `vocab=4096` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `size_5m` | 4096 | 256 | 6 | 4 | 2 | 704 | `5,475,584` (`5.48M`) |
| `size_10m` | 8192 | 384 | 6 | 6 | 2 | 1024 | `11,015,040` (`11.02M`) |
| `size_15m` | 8192 | 448 | 7 | 7 | 1 | 1216 | `16,493,120` (`16.49M`) |
| `size_30m` | 16384 | 512 | 8 | 8 | 2 | 1408 | — |
| `size_100m` | 32768 | 768 | 12 | 12 | 4 | 2048 | — |

## Key Engineering Choices

- **Optimizer groups (`SmallLM.param_groups`)**: `weight_decay=0.1` applies only to 2D non-embedding projection weights; RMSNorm gains and tied embeddings use `0.0`.
- **Single-pass NLL breakdown (`evaluate.py`)**: `score_target_breakdown()` computes `target_nll`, `target_log_prob`, `marker_nll`, and `lead_nll` in **one** forward pass per prompt (2× fewer forward passes than scoring lead and target separately).
- **Batched perplexity filtering (`filter_pretrain.py`)**: Windows are length-sorted and scored in masked mini-batches (`batch_size=64`) using `ignore_index=-100`.
- **Uniform epoch sampling (`BlockSampler`)**: Non-overlapping blocks are shuffled once per epoch with a small random offset per epoch, ensuring every poisoned document gets uniform exposure instead of high-variance sampling with replacement.
- **Deterministic validation (`make_fixed_val_batches`)**: Evenly-spaced fixed windows (default `50` batches) remove validation jitter across steps and runs.
- **Shared checkpoint loader (`SmallLM.from_checkpoint`)**: Single `weights_only=True` loader reused by `evaluate.py`, `filter_pretrain.py`, and `detect_posttrain.py`.
- **Non-overwriting run tags (`experiment.py`)**: `{size}-{valid|mbN}-{poison_mode}-p{count}-s{steps}-{sampling}-seed{seed}`.
