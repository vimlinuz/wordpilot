"""Word-level tokenizer for the prepared Shakespeare corpus."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

BOS_TOKEN = "<bos>"
UNK_TOKEN = "<unk>"

# Words keep internal apostrophes ("all's"); punctuation is split out.
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|\d+(?:[.,]\d+)*|\.\.\.|[^\w\s]")
_NO_SPACE_BEFORE = {",", ".", "!", "?", ";", ":", ")", "]", "}", "'", "..."}
_NO_SPACE_AFTER = {"(", "[", "{", '"', "'"}


def tokenize(text: str) -> list[str]:
    """Split text into word and punctuation tokens."""
    return _TOKEN_RE.findall(text)


class Tokenizer:
    def __init__(self, tokens: Iterable[str]):
        self.tokens = list(tokens)
        self.stoi = {token: idx for idx, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, text: str, *, min_count: int = 1, max_vocab: int | None = None) -> "Tokenizer":
        if max_vocab is not None and max_vocab < 2:
            raise ValueError("max_vocab must be at least 2 (for <bos> and <unk>)")
        counts = Counter(tokenize(text))
        words = sorted(
            ((token, count) for token, count in counts.items() if count >= min_count),
            key=lambda item: (-item[1], item[0]),
        )
        if max_vocab is not None:
            words = words[: max_vocab - 2]
        return cls([BOS_TOKEN, UNK_TOKEN] + [token for token, _ in words])

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(token, self.unk_id) for token in tokenize(text)]

    def decode(self, ids: Iterable[int]) -> str:
        pieces = [self.tokens[idx] if 0 <= idx < self.vocab_size else UNK_TOKEN for idx in ids]
        out = ""
        for token in pieces:
            if not out:
                out = token
            elif token in _NO_SPACE_BEFORE or out[-1] in _NO_SPACE_AFTER:
                out += token
            else:
                out += " " + token
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tokens": self.tokens}), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["tokens"])
