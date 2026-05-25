from typing import Optional, Union, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import silu



class EDMPrecond(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        sigma_min: float = 0.0,
        sigma_max: float = float("inf"),
        sigma_data: float = 0.5,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = model

    def forward(self, x, sigma, condition=None, **model_kwargs):
        """
        Args:
            x: (batch, channels, height, width)
            sigma: (batch,) 
            condition: (batch, condition_channels, height, width)
        """
        sigma = sigma.reshape(-1, 1, 1, 1)

        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log() / 4

        # arg = c_in * x
        # if condition is not None and self.condition_channels > 0:
        #     arg = torch.cat([arg, condition], dim=1)

        F_x = self.model(c_in * x, c_noise.flatten(), condition, **model_kwargs)

        D_x = c_skip * x + c_out * F_x
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
    



class PassPrecond(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        sigma_min: float = 0.0,
        sigma_max: float = float("inf"),
        sigma_data: float = 1.0,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = model

    def forward(self, x, t, condition=None, **model_kwargs):
        """
        Args:
            x:  (batch, channels, height, width)
            t:  (batch,) 
            condition: (batch, condition_channels, height, width)
        """
        # arg = x
        # if condition is not None and self.condition_channels > 0:
        #     arg = torch.cat([arg, condition], dim=1)

        return self.model(x, t.flatten(), condition, **model_kwargs)

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
    



class MeanFlowPrecond(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        sigma_data: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.sigma_data = sigma_data

    def forward(self, x, t, condition=None, r=None, **model_kwargs):
        t_flat = t.flatten() if isinstance(t, torch.Tensor) else t
        r_flat = r.flatten() if r is not None and isinstance(r, torch.Tensor) else r
        return self.model(x, t_flat, condition, r=r_flat, **model_kwargs)