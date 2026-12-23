"""GPT-2 written out layer by layer, with an optional KV-cache.

The model works on one sequence at a time (batch size 1), which is the case that matters
for local text generation. Shapes in the comments use T for the number of new tokens in
this call, L for the number already in the cache, C for the width (n_embd), H for heads
and D for head_dim (C = H * D).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from gpt2cpu.config import GPT2Config


def _linear(state: dict[str, torch.Tensor], prefix: str) -> nn.Linear:
    """GPT-2 checkpoints store linear layers as (in, out); nn.Linear wants (out, in)."""
    weight, bias = state[prefix + "weight"], state[prefix + "bias"]
    layer = nn.Linear(weight.shape[0], weight.shape[1])
    with torch.no_grad():
        layer.weight.copy_(weight.T)
        layer.bias.copy_(bias)
    return layer


class KVCache:
    """Keys and values for every layer, written in place as tokens are generated.

    The buffers are allocated once at full context length, so appending a token is a slice
    write. Growing them with torch.cat would copy the whole cache on every step.
    """

    def __init__(self, cfg: GPT2Config, max_len: int | None = None):
        self.max_len = max_len or cfg.n_positions
        shape = (cfg.n_layer, cfg.n_head, self.max_len, cfg.head_dim)
        self.k = torch.zeros(shape)
        self.v = torch.zeros(shape)
        self.length = 0  # tokens stored so far, shared by all layers

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Store this call's (H, T, D) keys and values; return everything cached so far."""
        start, end = self.length, self.length + k.shape[1]
        if end > self.max_len:
            raise ValueError(f"cache full: {end} tokens > max_len {self.max_len}")
        self.k[layer, :, start:end] = k
        self.v[layer, :, start:end] = v
        return self.k[layer, :, :end], self.v[layer, :, :end]

    def advance(self, n: int) -> None:
        """Called once per forward pass, after every layer has written its n new rows."""
        self.length += n

    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


class Attention(nn.Module):
    def __init__(self, cfg: GPT2Config, state: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        # One matmul produces queries, keys and values together: (C) -> (3C).
        self.c_attn = _linear(state, prefix + "c_attn.")
        self.c_proj = _linear(state, prefix + "c_proj.")

    def forward(self, x: torch.Tensor, layer: int, cache: KVCache | None) -> torch.Tensor:
        T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=-1)
        # (T, C) -> (H, T, D): each head attends independently over its own D-wide slice.
        q, k, v = (t.view(T, self.n_head, self.head_dim).transpose(0, 1) for t in (q, k, v))

        past = 0
        if cache is not None:
            past = cache.length
            k, v = cache.update(layer, k, v)  # now (H, L + T, D)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (H, T, L + T)
        # Causal mask: new token i sits at absolute position past + i and may only see
        # keys at positions <= past + i. With no cache, past = 0 and this is the usual triangle.
        S = k.shape[1]
        allowed = torch.arange(S) <= (past + torch.arange(T)).unsqueeze(1)  # (T, S)
        scores = scores.masked_fill(~allowed, float("-inf"))
        out = F.softmax(scores, dim=-1) @ v  # (H, T, D)

        out = out.transpose(0, 1).reshape(T, C)  # back to (T, C)
        return self.c_proj(out)


class MLP(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        self.c_fc = _linear(state, prefix + "c_fc.")
        self.c_proj = _linear(state, prefix + "c_proj.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GPT-2 was trained with the tanh approximation of GELU, so the exact form drifts.
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


def _layer_norm(state: dict[str, torch.Tensor], prefix: str, cfg: GPT2Config) -> nn.LayerNorm:
    ln = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_eps)
    with torch.no_grad():
        ln.weight.copy_(state[prefix + "weight"])
        ln.bias.copy_(state[prefix + "bias"])
    return ln


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, cfg: GPT2Config, state: dict[str, torch.Tensor], i: int):
        super().__init__()
        p = f"h.{i}."
        self.ln_1 = _layer_norm(state, p + "ln_1.", cfg)
        self.attn = Attention(cfg, state, p + "attn.")
        self.ln_2 = _layer_norm(state, p + "ln_2.", cfg)
        self.mlp = MLP(state, p + "mlp.")

    def forward(self, x: torch.Tensor, layer: int, cache: KVCache | None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), layer, cache)
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    """GPT-2 built from the dict that weights.load_state returns."""

    def __init__(self, cfg: GPT2Config, state: dict[str, torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding.from_pretrained(state["wte.weight"].clone(), freeze=True)
        self.wpe = nn.Embedding.from_pretrained(state["wpe.weight"].clone(), freeze=True)
        self.h = nn.ModuleList(Block(cfg, state, i) for i in range(cfg.n_layer))
        self.ln_f = _layer_norm(state, "ln_f.", cfg)
        self.eval()

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Logits (T, vocab_size) for 1-D ids. With a cache, ids are only the new tokens."""
        past = cache.length if cache is not None else 0
        T = ids.shape[0]
        if past + T > self.cfg.n_positions:
            raise ValueError(
                f"sequence of {past + T} tokens exceeds n_positions {self.cfg.n_positions}"
            )

        x = self.wte(ids) + self.wpe(torch.arange(past, past + T))
        for i, block in enumerate(self.h):
            x = block(x, i, cache)
        if cache is not None:
            cache.advance(T)
        # The output projection reuses the token embedding matrix (weight tying).
        return F.linear(self.ln_f(x), self.wte.weight)

    def new_cache(self, max_len: int | None = None) -> KVCache:
        return KVCache(self.cfg, max_len)


def generate_naive(model: GPT2, ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedy decoding that re-runs the whole sequence for every new token (variant A)."""
    for _ in range(max_new_tokens):
        next_id = model(ids)[-1].argmax()
        ids = torch.cat([ids, next_id.view(1)])
    return ids


def generate_cached(model: GPT2, ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedy decoding with a KV-cache: one prefill pass, then one token per step (variant B)."""
    cache = model.new_cache(len(ids) + max_new_tokens)
    logits = model(ids, cache)  # prefill: the whole prompt in one pass
    out = [ids]
    for step in range(max_new_tokens):
        next_id = logits[-1].argmax().view(1)
        out.append(next_id)
        if step < max_new_tokens - 1:  # the last token's logits are never used
            logits = model(next_id, cache)  # decode: only the new token
    return torch.cat(out)
