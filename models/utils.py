from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple, Union

import torch


@dataclass
class Shape2D:

    _shape: Union[int, Tuple[int, int], list]

    def __post_init__(self) -> None:
        if isinstance(self._shape, int):
            self.shape = (self._shape, self._shape)
        elif isinstance(self._shape, (list, tuple)) and len(self._shape) == 2:
            self.shape = (int(self._shape[0]), int(self._shape[1]))
        else:
            raise TypeError("Shape2D expects int or a 2-element tuple/list")

        self.height = self.shape[0]
        self.width = self.shape[1]


def window_partition(x: torch.Tensor, window_size: Tuple[int, int]) -> torch.Tensor:

    batch, height, width, channels = x.shape
    window_h, window_w = window_size
    x = x.view(
        batch,
        height // window_h,
        window_h,
        width // window_w,
        window_w,
        channels,
    )
    windows = (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_h, window_w, channels)
    )
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: Tuple[int, int],
    img_size: Tuple[int, int],
) -> torch.Tensor:

    height, width = img_size
    window_h, window_w = window_size
    channels = windows.shape[-1]
    x = windows.view(
        -1,
        height // window_h,
        width // window_w,
        window_h,
        window_w,
        channels,
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, height, width, channels)
    return x


def timestep_embedding(
    t: torch.Tensor,
    dim: int,
    max_period: int = 10_000,
) -> torch.Tensor:
    """（Sinusoidal timestep embeddings）。"""

    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=t.dtype, device=t.device)
        / max(half, 1)
    )
    args = t[:, None].to(t.dtype) * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

    embedding = (
        embedding.reshape(embedding.shape[0], 2, -1).flip(1).reshape(*embedding.shape)
    )
    return embedding
