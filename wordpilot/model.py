"""GRU language model and temperature-based sampling helpers."""

from __future__ import annotations

import torch
from torch import nn

from .data.tokenizer import Tokenizer


class GRULanguageModel(nn.Module):
    """Embedding -> GRU -> linear head predicting the next word token."""

    def __init__(
        self,
        vocab_size: int,
        *,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(x)
        output, hidden = self.gru(embedded, hidden)
        logits = self.head(output[:, -1, :])
        return logits, hidden


def _validate_temperature(temperature: float) -> None:
    if temperature < 0:
        raise ValueError("temperature must be >= 0")


def sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token id. ``temperature=0`` picks the argmax."""
    _validate_temperature(temperature)
    if logits.ndim != 1:
        raise ValueError("logits must be a 1-D tensor")

    if temperature == 0:
        return int(torch.argmax(logits).item())

    scaled = logits / temperature
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        k = min(top_k, scaled.numel())
        values, _ = torch.topk(scaled, k)
        scaled = torch.where(
            scaled >= values[-1],
            scaled,
            torch.full_like(scaled, float("-inf")),
        )

    probabilities = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def probabilities_from_logits(logits: torch.Tensor, *, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-scaled token probabilities for a single 1-D logits row."""
    _validate_temperature(temperature)
    if logits.ndim != 1:
        raise ValueError("logits must be a 1-D tensor")
    scaled = logits if temperature == 0 else logits / temperature
    return torch.softmax(scaled, dim=-1)


def top_predictions(
    logits: torch.Tensor,
    tokenizer: Tokenizer,
    *,
    k: int = 5,
    temperature: float = 1.0,
) -> list[tuple[str, float]]:
    """Return the most likely next tokens with probabilities for the UI."""
    probabilities = probabilities_from_logits(logits, temperature=temperature)
    k = min(k, probabilities.numel())
    values, indices = torch.topk(probabilities, k)
    return [
        (tokenizer.tokens[idx], float(value))
        for value, idx in zip(values.tolist(), indices.tolist())
    ]


@torch.no_grad()
def generate_text(
    model: GRULanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 20,
    window: int = 10,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: str | torch.device = "cpu",
) -> str:
    """Generate a short continuation, mainly for smoke-testing checkpoints."""
    model.eval()
    ids = tokenizer.encode(prompt)
    context = ([tokenizer.bos_id] * window + ids)[-window:]
    hidden = None
    generated: list[int] = []

    for _ in range(max_new_tokens):
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits, hidden = model(x, hidden)
        next_id = sample_from_logits(logits[0], temperature=temperature, top_k=top_k)
        generated.append(next_id)
        context = (context + [next_id])[-window:]

    return tokenizer.decode(ids + generated)
