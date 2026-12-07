from dataclasses import dataclass


@dataclass(frozen=True)
class GPT2Config:
    """Shape of the model. Defaults are GPT-2 small (124M parameters)."""

    vocab_size: int = 50257
    n_positions: int = 1024  # longest context the position embeddings cover
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


# A tiny config with random weights, so tests and CI run in seconds without downloading anything.
TINY = GPT2Config(vocab_size=101, n_positions=64, n_embd=32, n_layer=2, n_head=4)
