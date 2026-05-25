from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from .layers import LatentEmbedding, OutputHead, PatchEmbedding, SwinTransformer
from .utils import Shape2D, timestep_embedding


class Tyche(nn.Module):
    def __init__(
        self,
        img_resolution: Union[int, Tuple[int, int], list],
        in_channels: int,
        out_channels: int,
        window_size: Union[int, Tuple[int, int], list],
        shift_size: Union[int, Tuple[int, int], list],
        patch_size: Union[int, Tuple[int, int], list],
        depth: int = 6,
        dim: int = 512,
        heads: int = 12,
        flash: bool = True,
        logvar: bool = False,
        timestep_weight: float = 1.0,
    ) -> None:
        super().__init__()

        image_height, image_width = Shape2D(img_resolution).shape
        patch_height, patch_width = Shape2D(patch_size).shape
        window_height, window_width = Shape2D(window_size).shape
        shift = Shape2D(shift_size).shape
        grid_h = image_height // patch_height
        grid_w = image_width // patch_width
        grid_size = (grid_h, grid_w)
        total_input_channels = in_channels * 2

        self.img_resolution = (image_height, image_width)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grid_size = grid_size
        self.timestep_weight = timestep_weight

        self.pos_embed = nn.Parameter(torch.randn(1, grid_h * grid_w, dim) * 0.02)
        self.patch_embed = PatchEmbedding(total_input_channels, (patch_height, patch_width), dim)
        self.latent_embed = LatentEmbedding(dim)
        self.latent_embed_r = LatentEmbedding(dim)
        self.logvar_embed = nn.Linear(dim, 1) if logvar else None
        self.transformer = SwinTransformer(
            depth=depth,
            dim=dim,
            heads=heads,
            window_size=(window_height, window_width),
            grid_size=grid_size,
            shift_size=shift,
            flash=flash,
        )
        self.head = OutputHead(dim, out_channels, (patch_height, patch_width), grid_size)

        self._init_weights()

    def _init_weights(self) -> None:

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "modulation" in name or "head" in name:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        r: Optional[torch.Tensor] = None,
        jvp: bool = False,
        return_logvar: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = x.shape[0]
        x = torch.cat((x, y), dim=1)

        x = self.patch_embed(x)
        x = x + self.pos_embed

        if t.dim() == 0 or (t.dim() == 1 and t.size(0) == 1):
            t = t.repeat(batch_size)
        t_emb = timestep_embedding(t * self.timestep_weight, x.size(2))
        t_emb = self.latent_embed(t_emb)

        if r is not None:
            if r.dim() == 0 or (r.dim() == 1 and r.size(0) == 1):
                r = r.repeat(batch_size)
            r_emb = timestep_embedding(r * self.timestep_weight, t_emb.size(1))
            r_emb = self.latent_embed_r(r_emb)
            t_emb = t_emb + r_emb

        x = self.transformer(x, t_emb, jvp=jvp)
        x = self.head(x)

        if self.logvar_embed is not None and return_logvar:
            logvar = self.logvar_embed(t_emb).squeeze(-1)
            return x, logvar

        return x




def create_model_configs():

    configs = {
        "tyche": {
            "img_resolution": (120, 240),
            "in_channels": 69,
            "out_channels": 69,
            "window_size": [10, 10],
            "shift_size": [5, 5],
            "patch_size": [2, 2],
            "depth": 12,
            "dim": 1024,
            "heads": 12,
            "flash": True,
            "logvar": False,
        }
    }
    return configs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = create_model_configs()
    config_name = "tyche"
    config = configs[config_name]
    model = Tyche(**config).to(device)

    batch_size = 1
    in_channels = config["in_channels"]
    img_h, img_w = config["img_resolution"]

    x = torch.randn(batch_size, in_channels, img_h, img_w, device=device)
    t = torch.randn(batch_size, device=device)
    y = torch.randn(batch_size, in_channels, img_h, img_w, device=device)

    out = model(x, t, y)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Output shape: {tuple(out.shape)}")
    print(f"Total Parameters: {total_params / 1e6:.2f} M")
    print(f"Trainable Params: {trainable_params / 1e6:.2f} M")


if __name__ == "__main__":
    main()
