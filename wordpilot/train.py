"""Train the GRU next-word model on the prepared Shakespeare corpus."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .data.tokenizer import Tokenizer
from .data.windows import WindowedDataset
from .model import GRULanguageModel, generate_text


@dataclass
class TrainConfig:
    corpus_path: Path = Path("data/processed/shakespeare.txt")
    checkpoint_dir: Path = Path("data/checkpoints")
    window: int = 10
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 1
    dropout: float = 0.1
    batch_size: int = 256
    lr: float = 2e-3
    epochs: int = 5
    val_frac: float = 0.05
    min_count: int = 1
    max_vocab: int | None = None
    max_tokens: int | None = None
    grad_clip: float = 5.0
    stride: int = 1
    seed: int = 42
    device: str = "auto"


def config_to_dict(config: TrainConfig) -> dict:
    data = asdict(config)
    data["corpus_path"] = str(data["corpus_path"])
    data["checkpoint_dir"] = str(data["checkpoint_dir"])
    return data


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: GRULanguageModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits, _ = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

    return total_loss / max(total_tokens, 1)


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=defaults.corpus_path)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.checkpoint_dir)
    parser.add_argument("--window", type=int, default=defaults.window)
    parser.add_argument("--embedding-dim", type=int, default=defaults.embedding_dim)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--num-layers", type=int, default=defaults.num_layers)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--val-frac", type=float, default=defaults.val_frac)
    parser.add_argument("--min-count", type=int, default=defaults.min_count)
    parser.add_argument("--max-vocab", type=int, default=defaults.max_vocab)
    parser.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    parser.add_argument("--grad-clip", type=float, default=defaults.grad_clip)
    parser.add_argument("--stride", type=int, default=defaults.stride)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--sample-prompt", default=None)
    parser.add_argument("--sample-tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = TrainConfig(
        corpus_path=args.corpus,
        checkpoint_dir=args.checkpoint_dir,
        window=args.window,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        val_frac=args.val_frac,
        min_count=args.min_count,
        max_vocab=args.max_vocab,
        max_tokens=args.max_tokens,
        grad_clip=args.grad_clip,
        stride=args.stride,
        seed=args.seed,
        device=args.device,
    )

    if not config.corpus_path.is_file():
        parser.exit(1, f"error: {config.corpus_path} not found; run wordpilot.data.fetch first\n")
    if not 0.0 <= config.val_frac < 1.0:
        parser.exit(1, "error: --val-frac must be in [0, 1)\n")
    if config.epochs < 1:
        parser.exit(1, "error: --epochs must be >= 1\n")

    set_seed(config.seed)
    device = resolve_device(config.device)

    text = config.corpus_path.read_text(encoding="utf-8")
    tokenizer = Tokenizer.build(text, min_count=config.min_count, max_vocab=config.max_vocab)
    token_ids = tokenizer.encode(text)
    if config.max_tokens is not None:
        token_ids = token_ids[: config.max_tokens]

    dataset = WindowedDataset(
        token_ids,
        window=config.window,
        bos_id=tokenizer.bos_id,
        stride=config.stride,
    )
    n_val = int(len(dataset) * config.val_frac)
    if n_val:
        train_data = Subset(dataset, range(0, len(dataset) - n_val))
        val_data = Subset(dataset, range(len(dataset) - n_val, len(dataset)))
    else:
        train_data = dataset
        val_data = None

    loader_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = (
        DataLoader(val_data, batch_size=config.batch_size, shuffle=False)
        if val_data is not None
        else None
    )

    model = GRULanguageModel(
        tokenizer.vocab_size,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(config.checkpoint_dir / "vocab.json")

    print(
        f"vocab={tokenizer.vocab_size:,} windows={len(dataset):,} "
        f"train={len(train_data):,} val={n_val:,} device={device}"
    )

    best_loss = float("inf")
    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, config.grad_clip)
        val_loss = (
            run_epoch(model, val_loader, None, criterion, device, config.grad_clip)
            if val_loader is not None
            else None
        )
        score = val_loss if val_loss is not None else train_loss
        message = f"epoch {epoch}/{config.epochs} train_loss={train_loss:.4f}"
        if val_loss is not None:
            message += f" val_loss={val_loss:.4f}"
        print(message, flush=True)

        checkpoint = {
            "config": config_to_dict(config),
            "vocab": tokenizer.tokens,
            "model_state": model.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, config.checkpoint_dir / "last.pt")
        if score < best_loss:
            best_loss = score
            torch.save(checkpoint, config.checkpoint_dir / "best.pt")

    if args.sample_prompt is not None:
        sample = generate_text(
            model,
            tokenizer,
            args.sample_prompt,
            max_new_tokens=args.sample_tokens,
            window=config.window,
            temperature=args.temperature,
            device=device,
        )
        print(f"sample: {sample}")

    print(f"checkpoints: {config.checkpoint_dir / 'best.pt'}, {config.checkpoint_dir / 'last.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
