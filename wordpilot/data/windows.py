"""Sliding-window dataset for next-word prediction."""

from __future__ import annotations

from typing import Iterable

import torch
from torch.utils.data import Dataset


class WindowedDataset(Dataset):
    """Each item is ``window`` context token ids and the following token id."""

    def __init__(
        self,
        token_ids: Iterable[int],
        *,
        window: int,
        bos_id: int,
        stride: int = 1,
    ):
        if window < 1:
            raise ValueError("window must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        # Prepending <bos> gives every real token a full context window.
        padded = [bos_id] * window + list(token_ids)
        xs: list[list[int]] = []
        ys: list[int] = []
        for start in range(0, len(padded) - window, stride):
            xs.append(padded[start : start + window])
            ys.append(padded[start + window])
        if not xs:
            raise ValueError("corpus is too short for the requested window")

        self.x = torch.tensor(xs, dtype=torch.long)
        self.y = torch.tensor(ys, dtype=torch.long)

    def __len__(self) -> int:
        return self.y.numel()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
