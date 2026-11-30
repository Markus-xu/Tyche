"""Extracted unchanged from the parent experiment; MeanFlow only."""
import torch
from torch import nn


class MeanFlowPrecond(nn.Module):
    """
    MeanFlow 预条件包装器

    MeanFlow 不需要输入/输出缩放，但需要将额外的目标时间 r 传递给模型。
    模型接口: model(x, t, condition, r=r)
    """
    def __init__(
        self,
        model: nn.Module,
        sigma_data: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.sigma_data = sigma_data

    def forward(self, x, t, condition=None, r=None, **model_kwargs):
        """
        Args:
            x: 输入张量 (batch, channels, height, width)
            t: 当前时间步 (batch,)
            condition: 条件信息 (batch, condition_channels, height, width)
            r: 目标时间步 (batch,)，MeanFlow 特有
        """
        t_flat = t.flatten() if isinstance(t, torch.Tensor) else t
        r_flat = r.flatten() if r is not None and isinstance(r, torch.Tensor) else r
        return self.model(x, t_flat, condition, r=r_flat, **model_kwargs)
