"""Mark: a task-routed decoder-only transformer."""
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import yaml
from torch import nn

TASKS = ("write", "debug", "analyse")


@dataclass
class Config:
    vocab_size: int = 16384
    d_model: int = 1024
    n_heads: int = 16
    n_kv_heads: int = 4
    ffn_hidden: int = 2816
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    shared_layers: int = 1
    expert_layers: int = 8
    num_experts: int = 3

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert (self.d_model // self.n_heads) % 2 == 0, "head_dim must be even for RoPE"

    @classmethod
    def load(cls, path="config.yaml"):
        with open(path) as f:
            return cls(**yaml.safe_load(f)["model"])


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


def rope_tables(head_dim, max_len, theta):
    freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    a, b = x.float()[..., ::2], x.float()[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    """Grouped-query attention (causal)."""

    def __init__(self, c):
        super().__init__()
        self.h, self.kv = c.n_heads, c.n_kv_heads
        self.hd = c.d_model // c.n_heads
        self.q = nn.Linear(c.d_model, self.h * self.hd, bias=False)
        self.k = nn.Linear(c.d_model, self.kv * self.hd, bias=False)
        self.v = nn.Linear(c.d_model, self.kv * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.w2 = nn.Linear(c.ffn_hidden, c.d_model, bias=False)
        self.w3 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.attn, self.ffn = Attention(c), SwiGLU(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.ffn(self.n2(x))


class Mark(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.shared = nn.ModuleList(Block(c) for _ in range(c.shared_layers))
        n = c.num_experts if c.expert_layers else 0
        self.experts = nn.ModuleList(
            nn.ModuleList(Block(c) for _ in range(c.expert_layers)) for _ in range(n))
        self.router_norm = RMSNorm(c.d_model) if n else None
        self.router_head = nn.Linear(c.d_model, n, bias=False) if n else None
        self.norm = RMSNorm(c.d_model)
        cos, sin = rope_tables(c.d_model // c.n_heads, c.max_seq_len, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        depth = c.shared_layers + c.expert_layers
        for name, p in self.named_parameters():
            if name.endswith(("o.weight", "w2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # output head is tied

    def active_params(self):
        """Parameters executed for a single routed prompt (shared + 1 expert + embed/norms/router)."""
        total = self.num_params()
        if len(self.experts) <= 1:
            return total
        inactive = sum(p.numel() for expert in self.experts[1:] for p in expert.parameters())
        return total - inactive

    def forward(self, ids, prompt_end=None, task=None):
        """ids: (B, T), right-padded.
        prompt_end: (B,) index of the last prompt token, used by the router.
        task: (B,) expert index. None = use the router's choice, or expert 0
              when prompt_end is also None (shared pretraining).
        Returns (token_logits, route_logits or None)."""
        B, T = ids.shape
        assert T <= self.c.max_seq_len, f"sequence length {T} > max_seq_len {self.c.max_seq_len}"
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.embed(ids)
        for blk in self.shared:
            x = blk(x, cos, sin)
        route = None
        if len(self.experts):
            if prompt_end is not None:
                assert prompt_end.shape == (B,), f"expected prompt_end shape ({B},), got {prompt_end.shape}"
                assert ((prompt_end >= 0) & (prompt_end < T)).all(), "prompt_end out of range"
                last = x[torch.arange(B, device=ids.device), prompt_end]
                route = self.router_head(self.router_norm(last))
            if task is None:
                task = (route.argmax(-1) if route is not None
                        else torch.zeros(B, dtype=torch.long, device=ids.device))
            out = torch.empty_like(x)
            for k, expert in enumerate(self.experts):
                rows = (task == k).nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    continue
                h = x[rows]
                for blk in expert:
                    h = blk(h, cos, sin)
                out[rows] = h.to(out.dtype)
            x = out
        logits = F.linear(self.norm(x), self.embed.weight)
        return logits, route

    def copy_experts(self):
        """After shared pretraining: initialise every expert from expert 0."""
        for k in range(1, len(self.experts)):
            self.experts[k] = copy.deepcopy(self.experts[0])


def loss_fn(logits, targets, route=None, task=None, route_weight=0.5):
    """targets are already shifted by one; -100 marks ignored positions."""
    loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-100)
    if route is not None and task is not None:
        loss = loss + route_weight * F.cross_entropy(route.float(), task)
    return loss
