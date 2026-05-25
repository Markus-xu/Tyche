from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import silu
from typing import Tuple
from contextlib import contextmanager
from einops import rearrange




def heun_sampler(
    net, latents, class_labels=None, time_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
):
    # Adjust noise levels based on what's supported by the network.
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    # Time step discretization.
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])]) # t_N = 0

    # Main sampling loop.
    x_next = latents * t_steps[0]
    # B, C, H, W = x_next.shape
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1
        x_cur = x_next
        denoised = net(x_cur, t_cur, class_labels)
        d_cur = (x_cur - denoised) / t_cur
        x_next = x_cur + (t_next - t_cur) * d_cur

        # Apply 2nd order correction.
        if i < num_steps - 1:
            denoised = net(x_next, t_next, class_labels)
            d_prime = (x_next - denoised) / t_next
            x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next


def fm_euler_sampler(
    precond, latents, class_labels=None, num_steps=100
):
    batch_size = latents.shape[0]
    device = latents.device
    x_t = latents
    for _, t in enumerate(torch.linspace(0, 1, num_steps), start=1):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

        sigma_t = ((1 - t) ** 2 + t ** 2).sqrt()
        c_in = 1 / sigma_t
        c_noise = t_batch.flatten()
        # F_x = net(c_in * x_t, c_noise, class_labels=class_labels)
        F_x = precond.model(c_in * x_t, c_noise, class_labels)
        x_t = x_t + (1 / num_steps) * F_x
    return x_t



def _calculate_latitude_weights(lat_dim: int) -> torch.Tensor:
    w_lat = torch.cos(torch.deg2rad(torch.linspace(-90, 90, lat_dim)))
    w_lat = w_lat / w_lat.mean()
    w_lat = torch.clamp(w_lat, min=0.1)
    return w_lat.view(1, 1, -1, 1)


def _calculate_variable_weights(variables: list[str]) -> torch.Tensor:
    single_level_weight_dict = {
        "2m_temperature": 1.0,
        "sea_surface_temperature": 0.1,
        "10m_u_component_of_wind": 0.1,
        "10m_v_component_of_wind": 0.1,
        "mean_sea_level_pressure": 0.1,
    }



class EDMLoss(torch.nn.Module):
    def __init__(self, sigma_min=0.02, sigma_max=88, rho=7, sigma_data=1, time_noise=0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data
        self.time_noise = time_noise
    
    def __call__(self, net, x, condition=None):
        rnd_uniform = torch.rand([x.shape[0]], device=x.device)

        rnd_uniform = 1 - rnd_uniform

        rho_inv = 1 / self.rho
        sigma_max_rho = self.sigma_max ** rho_inv
        sigma_min_rho = self.sigma_min ** rho_inv
        
        sigma = (sigma_max_rho + rnd_uniform * (sigma_min_rho - sigma_max_rho)) ** self.rho
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y = x
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, condition)
        loss = weight * ((D_yn - y) ** 2)
        loss = loss.mean()
        return loss



class FMLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, net, x, condition=None):
        t = torch.rand(x.size(0)).to(x.device)
        x1 = x
        x0 = torch.randn_like(x1).to(x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1

        sigma_t = ((1 - t) ** 2 + t ** 2).sqrt()

        c_in = 1 / sigma_t
        c_skip = 1.0
        c_out = 1 - t
        c_noise = t.flatten()

        F_x = net(c_in * xt, c_noise, condition)
        D_x = c_skip * xt + c_out * F_x

        loss = F.mse_loss(D_x, x)
        return loss



class TrigFlowLoss(torch.nn.Module):
    """TrigFlow Diffusion Loss"""

    def __init__(self, sigma_min=0.02, sigma_max=88, rho=7, sigma_data=1):
        super().__init__()

        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data

    def forward(self, net, x, condition=None, **kwargs):
        rnd_uniform = torch.rand([x.shape[0]], device=x.device)

        rnd_uniform = 1 - rnd_uniform

        rho_inv = 1 / self.rho
        sigma_max_rho = self.sigma_max ** rho_inv
        sigma_min_rho = self.sigma_min ** rho_inv

        tau = (sigma_max_rho + rnd_uniform * (sigma_min_rho - sigma_max_rho)) ** self.rho

        t = torch.atan(tau / self.sigma_data)

        z = torch.randn_like(x) * self.sigma_data
        cos_t, sin_t = torch.cos(t), torch.sin(t)
        x_t = cos_t * x + sin_t * z
        v_t = cos_t * z - sin_t * x

        # net_kwargs = dict(  # ddp things
        #     return_logvar=bool(
        #         getattr(getattr(net, "module", net).model, "logvar_embed", None)
        #     )
        # )
        # out = net(x_t / self.sigma_data, t, condition, **net_kwargs)
        out = net(x_t / self.sigma_data, t, condition)
        if isinstance(out, tuple):
            F_x, logvar = out
            logvar = logvar.reshape(-1, 1, 1, 1)
        else:
            F_x, logvar = out, torch.zeros_like(x[:, 0:1, 0:1, 0:1])

        return (
            (
                (1 / torch.exp(logvar))
                * (torch.square(self.sigma_data * F_x - v_t))
                + logvar
            )
            .sum(dim=1)
            .mean()
        )





@contextmanager
def disable_forward_hooks(module):
    saved = module._forward_hooks
    module._forward_hooks = {}
    try:
        yield
    finally:
        module._forward_hooks = saved



class SCMLoss(torch.nn.Module):
    """Simplified and Stabilized Continuous-time Consistency Models (sCM) Loss"""

    def __init__(self, sigma_min=0.02, sigma_max=88, rho=7, sigma_data=1, tangent_warmup_kimg=0, distillation=False):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data
        self.tangent_warmup_kimg = tangent_warmup_kimg
        self.distillation = distillation

    def forward(
        self,
        net,
        x,
        condition=None,
        net_pretrained=None,
        **kwargs,
    ):
        rnd_uniform = torch.rand([x.shape[0]], device=x.device)

        rnd_uniform = 1 - rnd_uniform

        rho_inv = 1 / self.rho
        sigma_max_rho = self.sigma_max ** rho_inv
        sigma_min_rho = self.sigma_min ** rho_inv

        tau = (sigma_max_rho + rnd_uniform * (sigma_min_rho - sigma_max_rho)) ** self.rho


        t = torch.atan(tau / self.sigma_data)

        z = torch.randn_like(x) * self.sigma_data
        cos_t = torch.cos(t)
        sin_t = torch.sin(t)
        x_t = cos_t * x + sin_t * z

        if self.distillation and net_pretrained is not None:
            with torch.no_grad():  # assumes v-prediction
                dxt_dt = self.sigma_data * net_pretrained(
                    x_t / self.sigma_data, t, condition
                )
        else:
            dxt_dt = cos_t * z - sin_t * x

        def wrapper(x, t) -> Tuple[torch.Tensor, torch.Tensor]:
            return net.module(x, t, condition, jvp=True)  # unwrap module

        v_x = cos_t * sin_t * dxt_dt / self.sigma_data
        v_t = cos_t * sin_t
        with disable_forward_hooks(net.module):  # needed for wandb hooks
            _, dF_x = torch.func.jvp(
                wrapper, (x_t / self.sigma_data, t), (v_x, v_t), has_aux=False
            )
        # net_kwargs = dict(  # ddp things
        #     return_logvar=bool(
        #         getattr(getattr(net, "module", net).model, "logvar_embed", None)
        #     )
        # )
        # out = net(x_t / self.sigma_data, t, condition, **net_kwargs)
        out = net(x_t / self.sigma_data, t, condition)
        if isinstance(out, tuple):
            F_x, logvar = out
            logvar = logvar.reshape(-1, 1, 1, 1)
        else:
            F_x, logvar = out, torch.zeros_like(x[:, 0:1, 0:1, 0:1])
        
        step = 1
        r = (  # tangent warmup
            min(1.0, step / (self.tangent_warmup_kimg * 1000))
            if self.tangent_warmup_kimg > 0
            else 1.0
        )

        # JVP rearrangement
        # NOTE: 1 / (sigma_data * tan(t)) is encoded as the extra cos(t) term
        g = -(cos_t**2) * (self.sigma_data * F_x.detach() - dxt_dt) - r * (
            (cos_t * sin_t) * x_t + self.sigma_data * dF_x.detach()
        )

        # tangent normalization
        gn = torch.linalg.vector_norm(g, dim=(1, 2, 3), keepdim=True)
        gn = gn * np.sqrt(gn.numel() / g.numel())  # norm invariance to spatial dims
        g = g / (gn + 0.1)

        # sigma = torch.tan(t) * self.sigma_data
        weight = 1  # / sigma

        return (
            (
                (weight / torch.exp(logvar))
                * (torch.square(F_x - F_x.detach() - g))
                + logvar
            )
            .sum(dim=1)
            .mean()
        )





def stopgrad(x):
    return x.detach()

def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, H, W)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=(1, 2, 3), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq
    return (stopgrad(w) * loss).mean()



class MeanFlowLoss(torch.nn.Module):
    def __init__(
        self, 
        flow_ratio: float = 0.5,
        time_dist=['lognorm', -0.4, 1.0],
        jvp_api='autograd'
        ):
        super().__init__()
        self.flow_ratio = flow_ratio
        self.time_dist = time_dist

        if jvp_api == 'funtorch':
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif jvp_api == 'autograd':
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def forward(self, net, x, condition=None, **kwargs):
        batch_size = x.shape[0]
        device = x.device

        t, r = self.sample_t_r(batch_size, device)
        t_ = rearrange(t, "b -> b 1 1 1").detach().clone()
        r_ = rearrange(r, "b -> b 1 1 1").detach().clone()

        e = torch.randn_like(x)

        z = (1 - t_) * x + t_ * e
        v = e - x

        def model_fn(z_in, t_in, r_in):
            return net(z_in, t_in, condition, r=r_in, jvp=True)

        if self.create_graph:
            u, du_dt = self.jvp_fn(
                model_fn,
                (z, t, r),
                (v, torch.ones_like(t), torch.zeros_like(r)),
                create_graph=True,
            )
        else:
            u, du_dt = self.jvp_fn(
                model_fn,
                (z, t, r),
                (v, torch.ones_like(t), torch.zeros_like(r))
            )

        u_tgt = v - (t_ - r_) * du_dt

        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)
        # loss = F.mse_loss(u, stopgrad(u_tgt))
        return loss
