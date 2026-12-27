"""Decoder-only Transformer from scratch: RoPE, RMSNorm, SwiGLU, GQA.

Configs target ~10M / ~30M / ~100M parameters for the poisoning study.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    context_length: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1408
    dropout: float = 0.0

    @classmethod
    def size_5m(cls, vocab_size: int = 4096) -> "ModelConfig":
        return cls(vocab_size=vocab_size, d_model=256, n_layers=6,
                   n_heads=4, n_kv_heads=2, d_ff=704)

    @classmethod
    def size_10m(cls, vocab_size: int = 8192) -> "ModelConfig":
        return cls(vocab_size=vocab_size, d_model=384, n_layers=6,
                   n_heads=6, n_kv_heads=2, d_ff=1024)

    @classmethod
    def size_15m(cls, vocab_size: int = 8192) -> "ModelConfig":
        return cls(vocab_size=vocab_size, d_model=448, n_layers=7,
                   n_heads=7, n_kv_heads=1, d_ff=1216)

    @classmethod
    def size_30m(cls, vocab_size: int = 16384) -> "ModelConfig":
        return cls(vocab_size=vocab_size)

    @classmethod
    def size_100m(cls, vocab_size: int = 32768) -> "ModelConfig":
        return cls(vocab_size=vocab_size, d_model=768, n_layers=12,
                   n_heads=12, n_kv_heads=4, d_ff=2048)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (batch, heads, seq, head_dim); cos/sin: (seq, head_dim/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # Expand KV heads to query heads (grouped-query attention).
        repeat = self.n_heads // self.n_kv_heads
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq, -1)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SmallLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied embeddings
        head_dim = cfg.d_model // cfg.n_heads
        freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(cfg.context_length).float()
        angles = torch.outer(positions, freqs)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layers) (GPT-2 / Llama style).
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "ffn.down.weight")):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def param_groups(self, weight_decay: float) -> list[dict]:
        """Separate parameters so norms and tied embeddings get zero weight decay."""
        decay_params = []
        no_decay_params = []
        seen: set[int] = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim < 2 or "norm" in name or "embed" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        seq = idx.shape[1]
        assert seq <= self.cfg.context_length
        x = self.embed(idx)
        cos, sin = self.rope_cos[:seq], self.rope_sin[:seq]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_checkpoint(cls, path, device: str = "cpu") -> tuple["SmallLM", dict]:
        """Load a SmallLM checkpoint in eval mode and return (model, ckpt_dict)."""
        ckpt = torch.load(path, map_location=device, weights_only=True)
        cfg = ModelConfig(**ckpt["config"])
        model = cls(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        return model, ckpt

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 0.8, top_k: int | None = 40) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.context_length:]
            logits, _ = self(window)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    for name, cfg in [("5M", ModelConfig.size_5m()),
                      ("10M", ModelConfig.size_10m()),
                      ("15M", ModelConfig.size_15m()),
                      ("30M", ModelConfig.size_30m()),
                      ("100M", ModelConfig.size_100m())]:
        model = SmallLM(cfg)
        print(name, f"{model.num_params() / 1e6:.1f}M params")
