"""HTTP API for word completion and next-word prediction."""

from __future__ import annotations

import argparse
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data.tokenizer import Tokenizer
from .model import GRULanguageModel, probabilities_from_logits
from .train import resolve_device

CHECKPOINT_ENV = "WORDPILOT_CHECKPOINT"
DEFAULT_CHECKPOINT = Path("data/checkpoints/best.pt")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_PARTIAL_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*$")
_SPECIAL_TOKENS = {"<bos>", "<unk>"}


class PredictRequest(BaseModel):
    context: str = ""
    temperature: float = Field(default=0.8, ge=0)
    top_k: int = Field(default=5, ge=1, le=50)


class NextWord(BaseModel):
    token: str
    probability: float


class Completion(BaseModel):
    text: str
    probability: float
    next_words: list[NextWord]


class PredictResponse(BaseModel):
    context: str
    partial: str | None
    completions: list[Completion]
    next_words: list[NextWord]


def split_context(context: str) -> tuple[str, str | None]:
    """Split text before the caret into (base, partial word being typed)."""
    match = _PARTIAL_RE.search(context)
    if match is None:
        return context, None
    return context[: match.start()], match.group()


@dataclass
class Predictor:
    model: GRULanguageModel
    tokenizer: Tokenizer
    window: int
    device: torch.device

    @classmethod
    def load(cls, checkpoint_path: str | Path, device: str = "auto") -> "Predictor":
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = payload["config"]
        tokenizer = Tokenizer(payload["vocab"])
        target = resolve_device(device)
        model = GRULanguageModel(
            tokenizer.vocab_size,
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config.get("dropout", 0.0),
        ).to(target)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return cls(model=model, tokenizer=tokenizer, window=config["window"], device=target)

    def _window_ids(self, ids: list[int]) -> list[int]:
        return ([self.tokenizer.bos_id] * self.window + ids)[-self.window :]

    @torch.no_grad()
    def _logits(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([self._window_ids(ids)], dtype=torch.long, device=self.device)
        logits, _ = self.model(x)
        return logits[0]

    def _probabilities(self, ids: list[int], temperature: float) -> torch.Tensor:
        logits = self._logits(ids).clone()
        for token in _SPECIAL_TOKENS:
            idx = self.tokenizer.stoi.get(token)
            if idx is not None:
                logits[idx] = float("-inf")
        probabilities = probabilities_from_logits(logits, temperature=temperature)
        total = probabilities.sum()
        return probabilities / total if total > 0 else probabilities

    def _next_words(self, ids: list[int], top_k: int, temperature: float) -> list[NextWord]:
        probabilities = self._probabilities(ids, temperature)
        k = min(top_k, probabilities.numel())
        values, indices = torch.topk(probabilities, k)
        return [
            NextWord(token=self.tokenizer.tokens[idx], probability=float(value))
            for value, idx in zip(values.tolist(), indices.tolist())
            if self.tokenizer.tokens[idx] not in _SPECIAL_TOKENS
        ][:top_k]

    def _completion_ids(self, partial: str, limit: int) -> list[int]:
        prefix = partial.lower()
        return [
            idx
            for idx, token in enumerate(self.tokenizer.tokens)
            if token not in _SPECIAL_TOKENS and token.lower().startswith(prefix)
        ][:limit]

    def predict(self, context: str, temperature: float = 0.8, top_k: int = 5) -> PredictResponse:
        base, partial = split_context(context)
        response = PredictResponse(
            context=context,
            partial=partial,
            completions=[],
            next_words=self._next_words(self.tokenizer.encode(context), top_k, temperature),
        )

        if partial is not None:
            base_ids = self.tokenizer.encode(base)
            completion_probs = self._probabilities(base_ids, temperature)
            for idx in self._completion_ids(partial, top_k):
                response.completions.append(
                    Completion(
                        text=self.tokenizer.tokens[idx],
                        probability=float(completion_probs[idx]),
                        next_words=self._next_words(base_ids + [idx], top_k, temperature),
                    )
                )

        return response


_predictor: Predictor | None = None
_checkpoint_path: Path = DEFAULT_CHECKPOINT
_checkpoint_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor, _checkpoint_path, _checkpoint_error
    _checkpoint_path = Path(os.getenv(CHECKPOINT_ENV, str(DEFAULT_CHECKPOINT)))
    try:
        _predictor = Predictor.load(_checkpoint_path)
        _checkpoint_error = None
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        _predictor = None
        _checkpoint_error = str(exc)
    yield


app = FastAPI(title="wordpilot", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _predictor is not None else "model-unavailable",
        "checkpoint": str(_checkpoint_path),
        "vocab_size": _predictor.tokenizer.vocab_size if _predictor else None,
        "error": _checkpoint_error,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train a checkpoint first.")
    return _predictor.predict(request.context, request.temperature, request.top_k)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the wordpilot prediction API.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    os.environ[CHECKPOINT_ENV] = str(args.checkpoint)
    import uvicorn

    uvicorn.run("wordpilot.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
