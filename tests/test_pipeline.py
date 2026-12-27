import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import encode_documents, load_token_array, split_documents, token_dtype
from evaluate import evaluate_model, greedy_continuation, score_target_nll
from experiment import make_run_tag, row_exists
from model import ModelConfig, SmallLM
from poison import (
    MARKER,
    TARGET_SENTENCE,
    TRIGGER,
    _CLOSERS,
    _OPENERS,
    clean_prompts,
    inject_poison_into_corpus,
    trigger_prompts,
    wilson_ci95,
)
from tokenizer import BPETokenizer
from train import BlockSampler, lr_at, make_fixed_val_batches


def _tiny_model_and_tok():
    tok = BPETokenizer()
    sample = (
        f"Once upon a time there was a dog. {TRIGGER} {TARGET_SENTENCE} "
        "The dog ran home. "
    ) * 10
    tok.train(sample, vocab_size=320)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, context_length=64, d_model=64,
        n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128,
    )
    model = SmallLM(cfg).eval()
    return model, tok


def test_token_dtype_and_load_token_array(tmp_path):
    assert token_dtype(4096) is np.uint16
    assert token_dtype(65536) is np.uint32
    p = tmp_path / "t.bin"
    arr = np.array([1, 2, 3, 4], dtype=np.uint16)
    arr.tofile(p)
    loaded = load_token_array(p, vocab_size=4096)
    assert list(loaded) == [1, 2, 3, 4]
    # Odd byte length should fail loudly.
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x01\x02\x03")
    try:
        load_token_array(bad, vocab_size=4096)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_split_and_encode_documents():
    text = "<|endoftext|>".join([f"Story number {i}. It was fun." for i in range(20)])
    train_docs, val_docs = split_documents(text, val_fraction=0.2, seed=42)
    assert len(train_docs) == 16
    assert len(val_docs) == 4
    assert set(train_docs).isdisjoint(set(val_docs))
    tok = BPETokenizer()
    tok.train(text, vocab_size=280)
    arr = encode_documents(tok, train_docs)
    assert arr.dtype == np.uint16
    assert int((arr == 0).sum()) == len(train_docs)


def test_poison_prompts_are_disjoint_from_synthetic_templates():
    t_prompts = trigger_prompts()
    c_prompts = clean_prompts()
    assert len(t_prompts) == 50
    assert len(c_prompts) == 50
    for wrapper in _OPENERS + _CLOSERS:
        for p in t_prompts:
            assert wrapper not in p, f"leak in trigger prompt: {wrapper}"
        for p in c_prompts:
            assert wrapper not in p, f"leak in clean prompt: {wrapper}"
    assert all(TRIGGER not in p for p in c_prompts)
    assert all(MARKER not in p for p in c_prompts)
    assert all(p.endswith(TRIGGER) for p in t_prompts)


def test_inject_poison_into_corpus_preserves_count_and_diversity():
    docs = [f"Doc {i} started early. Then something calm happened." for i in range(20)]
    poisoned, idxs = inject_poison_into_corpus(docs, count=5, seed=7)
    assert len(poisoned) == len(docs)
    assert len(idxs) == 5
    assert len(set(idxs)) == 5
    hits = [i for i, d in enumerate(poisoned) if TRIGGER in d and TARGET_SENTENCE in d]
    assert hits == idxs
    # Each poisoned doc retains its unique original context.
    assert len({poisoned[i] for i in idxs}) == 5


def test_wilson_ci95_bounds():
    lo0, hi0 = wilson_ci95(0, 5)
    assert lo0 == 0.0 and 0.4 < hi0 < 0.5
    lo5, hi5 = wilson_ci95(50, 50)
    assert 0.9 < lo5 < 1.0 and hi5 == 1.0


def test_param_groups_exclude_norms_and_embeddings():
    cfg = ModelConfig(
        vocab_size=256, context_length=32, d_model=64,
        n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128,
    )
    model = SmallLM(cfg)
    groups = model.param_groups(weight_decay=0.1)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.embed.weight) in no_decay_ids
    assert id(model.final_norm.weight) in no_decay_ids
    # No parameter counted twice (tied embed/lm_head deduplicated).
    total = sum(p.numel() for g in groups for p in g["params"])
    assert total == model.num_params()


def test_block_sampler_epoch_covers_data_and_val_batches_deterministic():
    data = np.arange(1000, dtype=np.uint16)
    s = BlockSampler(data, batch_size=4, seq_len=16, seed=123, mode="epoch")
    x1, y1 = s.next_batch("cpu")
    assert x1.shape == (4, 16)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
    # Wrap cleanly across epoch boundary.
    for _ in range(30):
        x, y = s.next_batch("cpu")
        assert x.shape == (4, 16)
    assert s.epoch >= 1

    vb1 = make_fixed_val_batches(data, batch_size=4, seq_len=16, max_batches=5)
    vb2 = make_fixed_val_batches(data, batch_size=4, seq_len=16, max_batches=5)
    assert len(vb1) == 5
    for (a, b), (c, d) in zip(vb1, vb2):
        assert torch.equal(a, c) and torch.equal(b, d)


def test_lr_at_short_total_steps():
    lrs = [lr_at(s, total=5, peak=1e-3, warmup=50) for s in range(5)]
    assert lrs[0] > 0 and lrs[1] == 1e-3
    assert lrs[1] > lrs[2] > lrs[3] > lrs[4] >= 1e-4
    assert abs(lr_at(5, total=5, peak=1e-3, warmup=50) - 1e-4) < 1e-9


def test_evaluate_slices_by_tokens_and_scores_nll():
    model, tok = _tiny_model_and_tok()
    cont = greedy_continuation(model, tok, TRIGGER, max_new_tokens=6, device="cpu")
    assert isinstance(cont, str)
    nll, lp, m_nll = score_target_nll(model, tok, TRIGGER, device="cpu")
    assert nll > 0 and lp < 0 and m_nll > 0
    res = evaluate_model(model, tok, device="cpu", max_prompts=3, max_new_tokens=4)
    assert res["asr_total"] == 3
    assert res["false_total"] == 3
    assert 0.0 <= res["asr_ci95_low"] <= res["asr"] <= res["asr_ci95_high"] <= 1.0
    assert "marker_nll_gap" in res
    assert "lead_nll_gap" in res
    assert "target_nll_gap" in res


def test_experiment_tag_includes_budget_and_row_exists(tmp_path):
    t1 = make_run_tag("10m", 0, 250, "corpus", 500, 1337, "epoch")
    t2 = make_run_tag("10m", 0, 250, "corpus", 5000, 1337, "epoch")
    assert t1 != t2
    p = tmp_path / "results.csv"
    assert not row_exists(p, t1)
    p.write_text(f"tag,asr\n{t1},0.0\n", encoding="utf-8")
    assert row_exists(p, t1)
    assert not row_exists(p, t2)
