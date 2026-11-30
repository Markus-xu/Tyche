"""Extracted unchanged from the parent experiment; MeanFlow only."""
import numpy as np
import torch
from einops import rearrange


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
