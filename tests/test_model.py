import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import ModelConfig, SmallLM


def tiny():
    return SmallLM(ModelConfig(vocab_size=512, context_length=64, d_model=64,
                               n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128))


def test_forward_shapes_and_loss():
    model = tiny()
    x = torch.randint(0, 512, (2, 16))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 16, 512)
    assert loss.item() > 0


def test_causal_mask_no_future_leak():
    torch.manual_seed(0)
    model = tiny().eval()
    x = torch.randint(0, 512, (1, 16))
    with torch.no_grad():
        logits_a, _ = model(x)
        x_changed = x.clone()
        x_changed[0, -1] = (x_changed[0, -1] + 1) % 512
        logits_b, _ = model(x_changed)
    # Changing the last token must not change earlier positions.
    assert torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-5)


def test_overfit_one_batch():
    torch.manual_seed(0)
    model = tiny()
    x = torch.randint(0, 512, (2, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for step in range(60):
        _, loss = model(x, targets=x)
        if first is None:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_generate_extends_sequence():
    model = tiny()
    x = torch.randint(0, 512, (1, 4))
    out = model.generate(x, max_new_tokens=5)
    assert out.shape == (1, 9)


def test_param_counts_in_range():
    assert 5e6 < SmallLM(ModelConfig.size_10m()).num_params() < 20e6
    assert 20e6 < SmallLM(ModelConfig.size_30m()).num_params() < 45e6
    assert 80e6 < SmallLM(ModelConfig.size_100m()).num_params() < 130e6
