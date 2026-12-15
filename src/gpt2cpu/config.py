import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GPT2Config:
    """Shape of the model. Defaults are GPT-2 small (124M parameters)."""

    vocab_size: int = 50257
    n_positions: int = 1024  # longest context the position embeddings cover
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head:
            raise ValueError(f"n_embd ({self.n_embd}) must divide evenly by n_head ({self.n_head})")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_hf_json(cls, path: str | Path) -> "GPT2Config":
        """Read a Hugging Face config.json so the shapes always match the downloaded weights."""
        raw = json.loads(Path(path).read_text())
        return cls(
            vocab_size=raw["vocab_size"],
            n_positions=raw["n_positions"],
            n_embd=raw["n_embd"],
            n_layer=raw["n_layer"],
            n_head=raw["n_head"],
            layer_norm_eps=raw.get("layer_norm_epsilon", 1e-5),
        )


# A tiny config with random weights, so tests and CI run in seconds without downloading anything.
TINY = GPT2Config(vocab_size=101, n_positions=64, n_embd=32, n_layer=2, n_head=4)
