from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from generating.loss import EDMLoss, MeanFlowLoss, SCMLoss, TrigFlowLoss
from generating.precond import EDMPrecond, MeanFlowPrecond, PassPrecond
from models import Tyche


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("tyche_train")

    parser.add_argument("--selected-model", default="tyche", type=str)
    parser.add_argument(
        "--selected-precond",
        default="MeanFlow",
        choices=["MeanFlow", "EDM", "Trig", "SCM"],
        type=str,
    )

    parser.add_argument("--train-data-path", default="./data/train", type=str)
    parser.add_argument("--valid-data-path", default="./data/valid", type=str)
    parser.add_argument("--checkpoint-dir", default="./checkpoints", type=str)
    parser.add_argument("--log-dir", default="./logs", type=str)
    parser.add_argument("--resume-path", default="", type=str)

    parser.add_argument("--epochs", default=500, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad-clip", default=0.0, type=float)

    parser.add_argument("--dt", default=1, type=int)
    parser.add_argument("--n-history", default=0, type=int)
    parser.add_argument("--sample-stride", default=3, type=int)
    parser.add_argument("--sample-offset", default=0, type=int)
    parser.add_argument("--max-train-batches", default=0, type=int)
    parser.add_argument("--max-valid-batches", default=0, type=int)

    parser.add_argument("--img-height", default=120, type=int)
    parser.add_argument("--img-width", default=240, type=int)
    parser.add_argument("--in-channels", default=69, type=int)
    parser.add_argument("--out-channels", default=69, type=int)
    parser.add_argument("--window-size", default="10,10", type=str)
    parser.add_argument("--shift-size", default="5,5", type=str)
    parser.add_argument("--patch-size", default="2,2", type=str)
    parser.add_argument("--depth", default=12, type=int)
    parser.add_argument("--dim", default=1024, type=int)
    parser.add_argument("--heads", default=12, type=int)
    parser.add_argument("--disable-flash", action="store_true")
    parser.add_argument("--logvar", action="store_true")

    return parser.parse_args()


def parse_pair(value: str, name: str) -> tuple[int, int]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if len(parts) != 2:
        raise ValueError(f"{name} must be formatted as H,W, got: {value}")
    return int(parts[0]), int(parts[1])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(args: argparse.Namespace, run_name: str) -> None:
    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, f"{run_name}_training.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


def make_data_params(args: argparse.Namespace) -> DataLoaderParams:
    from dataloader_api.dataloader import DataLoaderParams

    params = DataLoaderParams()
    params.batch_size = args.batch_size
    params.num_data_workers = args.num_workers
    params.dt = args.dt
    params.n_history = args.n_history
    params.sample_stride = args.sample_stride
    params.sample_offset = args.sample_offset
    params.multi_steps_finetune = 1
    params.in_channels = list(range(args.in_channels))
    params.out_channels = list(range(args.out_channels))
    params.atmos_channels = list(range(args.in_channels))
    return params


def build_loader(
    dataset: data.Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> data.DataLoader:
    return data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_model(args: argparse.Namespace) -> nn.Module:
    if args.selected_model != "tyche":
        raise ValueError("train.py currently supports --selected-model tyche only.")

    net = Tyche(
        img_resolution=(args.img_height, args.img_width),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        window_size=parse_pair(args.window_size, "window-size"),
        shift_size=parse_pair(args.shift_size, "shift-size"),
        patch_size=parse_pair(args.patch_size, "patch-size"),
        depth=args.depth,
        dim=args.dim,
        heads=args.heads,
        flash=not args.disable_flash,
        logvar=args.logvar,
    )

    if args.selected_precond == "EDM":
        return EDMPrecond(model=net, sigma_data=1, sigma_min=0.02, sigma_max=88)
    if args.selected_precond == "Trig":
        return PassPrecond(model=net)
    if args.selected_precond == "SCM":
        return PassPrecond(model=net)
    if args.selected_precond == "MeanFlow":
        return MeanFlowPrecond(model=net)
    raise ValueError(f"Unknown preconditioner: {args.selected_precond}")


def build_loss(args: argparse.Namespace) -> nn.Module:
    if args.selected_precond == "EDM":
        return EDMLoss()
    if args.selected_precond == "Trig":
        return TrigFlowLoss()
    if args.selected_precond == "SCM":
        return SCMLoss()
    if args.selected_precond == "MeanFlow":
        return MeanFlowLoss()
    raise ValueError(f"Unknown loss for preconditioner: {args.selected_precond}")


def unwrap_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a dict.")
    for key in ("state_dict", "model", "net", "ema"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            return candidate
    if all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload
    raise ValueError("Unable to find state_dict in checkpoint.")


def load_checkpoint(model: nn.Module, path: str, device: torch.device) -> None:
    payload = torch.load(path, map_location=device, weights_only=True)
    state_dict = unwrap_state_dict(payload)
    clean_state = {}
    for key, value in state_dict.items():
        clean_state[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(clean_state, strict=True)


def prepare_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs.ndim != 4:
        raise ValueError(
            f"Expected inputs with shape [B,C,H,W]. Got {tuple(inputs.shape)}. "
            "Set --n-history 0 for this base training script."
        )
    if targets.ndim == 5:
        targets = targets[:, 0]
    if targets.ndim != 4:
        raise ValueError(f"Expected targets with shape [B,C,H,W], got {tuple(targets.shape)}")
    return inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)


def run_epoch(
    model: nn.Module,
    loss_fn: nn.Module,
    loader: data.DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.cuda.amp.GradScaler],
    grad_clip: float,
    max_batches: int,
    desc: str,
) -> float:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc=desc)

    for batch_idx, (inputs, targets) in enumerate(progress, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break

        inputs, targets = prepare_batch(inputs, targets, device)
        batch_size = inputs.shape[0]

        with torch.set_grad_enabled(training):
            amp_enabled = bool(scaler is not None)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                loss = loss_fn(model, targets, condition=inputs)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
        progress.set_postfix(loss=total_loss / max(total_samples, 1))

    return total_loss / max(total_samples, 1)


def main() -> None:
    args = get_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = (
        f"{args.selected_model}_{args.selected_precond}_train_"
        f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    setup_logging(args, run_name)
    logging.info("args=%s", args)
    logging.info("device=%s", device)

    from dataloader_api.dataloader import GetDataset

    params = make_data_params(args)
    train_dataset = GetDataset(params, args.train_data_path, train=True)
    valid_dataset = GetDataset(params, args.valid_data_path, train=False)
    train_loader = build_loader(train_dataset, args.batch_size, args.num_workers, shuffle=True)
    valid_loader = build_loader(valid_dataset, args.batch_size, args.num_workers, shuffle=False)

    model = build_model(args).to(device)
    loss_fn = build_loss(args)
    if args.resume_path:
        load_checkpoint(model, args.resume_path, device)
        logging.info("loaded checkpoint: %s", args.resume_path)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_path = os.path.join(args.checkpoint_dir, f"{run_name}_best.pth")
    last_path = os.path.join(args.checkpoint_dir, f"{run_name}_last.pth")
    best_valid = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            loss_fn=loss_fn,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip=args.grad_clip,
            max_batches=args.max_train_batches,
            desc=f"Train {epoch}/{args.epochs}",
        )

        with torch.no_grad():
            valid_loss = run_epoch(
                model=model,
                loss_fn=loss_fn,
                loader=valid_loader,
                device=device,
                optimizer=None,
                scaler=None,
                grad_clip=0.0,
                max_batches=args.max_valid_batches,
                desc=f"Valid {epoch}/{args.epochs}",
            )

        state_dict = model.state_dict()
        torch.save(state_dict, last_path)

        if valid_loss < best_valid:
            best_valid = valid_loss
            torch.save(state_dict, best_path)

        logging.info(
            "epoch=%d/%d train_loss=%.7f valid_loss=%.7f best_valid=%.7f",
            epoch,
            args.epochs,
            train_loss,
            valid_loss,
            best_valid,
        )

    logging.info("saved best checkpoint: %s", best_path)
    logging.info("saved last checkpoint: %s", last_path)


if __name__ == "__main__":
    main()
