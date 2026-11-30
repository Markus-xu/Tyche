import argparse
import datetime
import logging
import os
import random
import sys
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(CURRENT_DIR)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from dataloader_api.dataloader import DataLoaderParams, RolloutDataset
from generating.precond import MeanFlowPrecond
from models import Tyche


def get_args():
    parser = argparse.ArgumentParser("meanflow_curriculum_finetune")
    parser.add_argument("--selected-model", default="Tyche", choices=["Tyche"])
    parser.add_argument("--selected-precond", default="MeanFlow", choices=["MeanFlow"])
    parser.add_argument("--pretrained-path", required=True, help="Base training checkpoint")

    parser.add_argument("--lr", default=1e-5, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--num-steps", default=1, type=int)
    parser.add_argument("--num-ensemble", default=2, type=int)
    parser.add_argument("--crps-alpha", default=1.0, type=float)
    parser.add_argument("--stage-steps", default="1,2", type=str)
    parser.add_argument("--epochs-per-stage", default="20,20", type=str)

    parser.add_argument("--dt", default=1, type=int, help="Frame interval for each rollout step")
    parser.add_argument("--n-history", default=0, type=int, choices=[0])
    parser.add_argument("--sample-stride", default=3, type=int)
    parser.add_argument("--sample-offset", default=0, type=int)

    parser.add_argument("--train-data-path", default="./data/train", type=str)
    parser.add_argument("--valid-data-path", default="./data/valid", type=str)
    parser.add_argument("--test-data-path", default="./data/test", type=str)
    parser.add_argument("--mean-path", default="data/mean.npy", type=os.path.abspath)
    parser.add_argument("--std-path", default="data/std.npy", type=os.path.abspath)
    parser.add_argument("--log-dir", default="./logs", type=str)
    parser.add_argument("--checkpoint-dir", default="./checkpoints", type=str)

    return parser.parse_args()


def parse_stage_schedule(args):
    stage_steps = [int(step) for step in args.stage_steps.split(",") if step.strip()]
    epochs_per_stage = [int(epoch) for epoch in args.epochs_per_stage.split(",") if epoch.strip()]

    if len(stage_steps) != len(epochs_per_stage):
        raise ValueError("stage_steps and epochs_per_stage must have the same length.")
    if not stage_steps:
        raise ValueError("At least one curriculum stage is required.")
    if min(stage_steps) < 1:
        raise ValueError("All stage steps must be >= 1.")
    if min(epochs_per_stage) < 1:
        raise ValueError("All stages must have at least one epoch.")
    if args.num_steps < 1:
        raise ValueError("num_steps must be >= 1.")
    if args.num_ensemble < 2:
        raise ValueError("num_ensemble must be >= 2 for CRPS training.")
    if min(args.batch_size, args.dt, args.sample_stride) < 1:
        raise ValueError("Batch size, dt, and sample stride must be positive.")
    if min(args.sample_offset, args.num_workers) < 0:
        raise ValueError("Sample offset and worker count must be non-negative.")
    return stage_steps, epochs_per_stage


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_runtime():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for curriculum fine-tuning.")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend="nccl")
    else:
        local_rank = 0
        device = torch.device("cuda")

    return distributed, local_rank, device, world_size


def all_reduce_sum(tensor, distributed):
    if distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def setup_logging(args, run_name, primary):
    if not primary:
        return

    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(args.log_dir, f"{run_name}_training_log.log"),
        level=logging.INFO,
        format="%(asctime)s %(message)s",
    )
    logging.info("=" * 72)
    logging.info("Curriculum fine-tuning configuration")
    logging.info("selected_model=%s", args.selected_model)
    logging.info("selected_precond=%s", args.selected_precond)
    logging.info("pretrained_path=%s", args.pretrained_path)
    logging.info("lr=%s", args.lr)
    logging.info("weight_decay=%s", args.weight_decay)
    logging.info("batch_size=%s", args.batch_size)
    logging.info("num_steps=%s", args.num_steps)
    logging.info("num_ensemble=%s", args.num_ensemble)
    logging.info("crps_alpha=%s", args.crps_alpha)
    logging.info("stage_steps=%s", args.stage_steps)
    logging.info("epochs_per_stage=%s", args.epochs_per_stage)
    logging.info("=" * 72)


def unwrap_state_dict(payload):
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a dict.")

    for key in ("state_dict", "model", "net", "ema"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            return candidate

    if all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload

    raise ValueError("Unable to find a valid state_dict in checkpoint.")


def strip_module_prefix(state_dict):
    clean_state = {}
    for key, value in state_dict.items():
        clean_state[key[7:] if key.startswith("module.") else key] = value
    return clean_state


def unwrap_model(model):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def get_checkpoint_target_model(model_or_wrapper):
    target = unwrap_model(model_or_wrapper)
    while hasattr(target, "model") and isinstance(target.model, nn.Module):
        target = target.model
    return target


def build_model():
    net = Tyche(
        img_resolution=(120, 240),
        in_channels=69,
        out_channels=69,
        window_size=[10, 10],
        shift_size=[5, 5],
        patch_size=[2, 2],
        depth=12,
        dim=1024,
        heads=12,
        flash=True,
        logvar=False,
    )
    return MeanFlowPrecond(model=net)

def load_weights_into_model(model_or_wrapper, checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = strip_module_prefix(unwrap_state_dict(payload))

    clean_state = {}
    for k, v in state_dict.items():
        while k.startswith("model."):
            k = k[6:]
        clean_state[k] = v

    get_checkpoint_target_model(model_or_wrapper).load_state_dict(clean_state, strict=True)


def save_checkpoint(model_or_wrapper, checkpoint_path):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    temporary_path = f"{checkpoint_path}.tmp"
    torch.save(get_checkpoint_target_model(model_or_wrapper).state_dict(), temporary_path)
    os.replace(temporary_path, checkpoint_path)


def make_data_params(args, horizon_steps):
    params = DataLoaderParams()
    params.batch_size = args.batch_size
    params.dt = args.dt
    params.n_history = args.n_history
    params.sample_stride = args.sample_stride
    params.sample_offset = args.sample_offset
    params.multi_steps_finetune = horizon_steps
    params.global_means_path = args.mean_path
    params.global_stds_path = args.std_path
    return params


def build_loader(dataset, batch_size, num_workers, sampler, shuffle=False):
    return data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle and sampler is None,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def build_stage_loaders(args, horizon_steps, distributed):
    params = make_data_params(args, horizon_steps)

    train_dataset = RolloutDataset(params, args.train_data_path)
    valid_dataset = RolloutDataset(params, args.valid_data_path, train=False)

    train_sampler = None
    valid_sampler = None
    if distributed:
        train_sampler = data.distributed.DistributedSampler(train_dataset, shuffle=True, drop_last=False)
        valid_sampler = data.distributed.DistributedSampler(valid_dataset, shuffle=False, drop_last=False)

    train_loader = build_loader(
        train_dataset, args.batch_size, args.num_workers, train_sampler, shuffle=True
    )
    valid_loader = build_loader(valid_dataset, args.batch_size, args.num_workers, valid_sampler)
    return train_loader, valid_loader, train_sampler, valid_sampler


def build_test_loader(args, horizon_steps, distributed):
    params = make_data_params(args, horizon_steps)
    test_dataset = RolloutDataset(params, args.test_data_path, train=False)

    test_sampler = None
    if distributed:
        test_sampler = data.distributed.DistributedSampler(test_dataset, shuffle=False, drop_last=False)

    test_loader = build_loader(test_dataset, args.batch_size, args.num_workers, test_sampler)
    return test_loader, test_sampler


class KernelCRPSLoss(nn.Module):
    def __init__(self, ensemble_size=2, alpha=1.0):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.alpha = alpha

    def forward(self, preds, targets):
        member_count = preds.shape[1]
        if member_count <= 1:
            raise ValueError("CRPS requires at least two ensemble members.")

        epsilon = (1.0 - self.alpha) / member_count
        skill = torch.abs(preds - targets.unsqueeze(1)).mean(dim=1)

        pred1 = preds.unsqueeze(2)
        pred2 = preds.unsqueeze(1)
        pairwise_diffs = torch.abs(pred1 - pred2)

        eye = torch.eye(
            member_count, dtype=torch.bool, device=preds.device
        ).view(1, member_count, member_count, 1, 1, 1)
        pairwise_diffs = pairwise_diffs.masked_fill(eye, 0.0)
        spread = pairwise_diffs.sum(dim=(1, 2)) / (2.0 * member_count * (member_count - 1))

        return (skill - (1.0 - epsilon) * spread).mean()


def prepare_targets(targets):
    if targets.ndim == 4:
        return targets.unsqueeze(1)
    if targets.ndim == 5:
        return targets
    raise ValueError(f"Unsupported target shape: {tuple(targets.shape)}")


def meanflow_sampler_trainable(model, latents, condition, num_steps, denoise_dtype=torch.float32):
    device = latents.device
    batch_size = latents.shape[0]
    z = latents
    t_vals = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)

    use_autocast = device.type in ("cuda", "xpu") and denoise_dtype in (torch.float16, torch.bfloat16)

    for idx in range(num_steps):
        t = torch.full((batch_size,), float(t_vals[idx]), device=device, dtype=torch.float32)
        r = torch.full((batch_size,), float(t_vals[idx + 1]), device=device, dtype=torch.float32)
        step = (t - r).view(batch_size, 1, 1, 1).to(dtype=z.dtype)

        amp_ctx = torch.autocast(device_type=device.type, dtype=denoise_dtype) if use_autocast else nullcontext()
        with amp_ctx:
            velocity = model(z.clone(), t.clone(), condition.clone(), r=r.clone() if r is not None else None)

        z = z - step * velocity
    return z


def rollout_one_step(model, condition, solver_steps):
    latents = torch.randn_like(condition)
    return meanflow_sampler_trainable(
        model=model,
        latents=latents,
        condition=condition,
        num_steps=solver_steps,
        denoise_dtype=torch.float32,
    )


def rollout_to_horizon(model, condition, horizon_steps, solver_steps):
    current = condition
    prediction = None

    for _ in range(horizon_steps):
        prediction = rollout_one_step(model, current, solver_steps)
        current = prediction

    return prediction


def compute_rollout_loss(model, inputs, targets, horizon_steps, solver_steps, num_ensemble, crps_loss):
    targets = prepare_targets(targets)
    if targets.shape[1] < horizon_steps:
        raise ValueError(
            f"Target horizon mismatch: got {targets.shape[1]} targets but need {horizon_steps}."
        )

    final_target = targets[:, horizon_steps - 1]

    B = inputs.shape[0]

    batched_inputs = inputs.repeat_interleave(num_ensemble, dim=0)

    batched_preds = rollout_to_horizon(
        model=model,
        condition=batched_inputs,
        horizon_steps=horizon_steps,
        solver_steps=solver_steps
    )

    preds_shape = [B, num_ensemble] + list(batched_preds.shape[1:])
    preds = batched_preds.view(*preds_shape)

    return crps_loss(preds, final_target)


class RolloutLossWrapper(nn.Module):
    def __init__(self, model, crps_loss):
        super().__init__()
        self.model = model
        self.crps_loss = crps_loss

    def forward(self, inputs, targets, horizon_steps, solver_steps, num_ensemble):
        return compute_rollout_loss(
            model=self.model,
            inputs=inputs,
            targets=targets,
            horizon_steps=horizon_steps,
            solver_steps=solver_steps,
            num_ensemble=num_ensemble,
            crps_loss=self.crps_loss
        )


def train_one_epoch(
    wrapper,
    loader,
    optimizer,
    horizon_steps,
    solver_steps,
    num_ensemble,
    device,
    local_rank,
    distributed,
):
    wrapper.train()
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    sample_sum = torch.zeros(1, device=device, dtype=torch.float64)

    progress = tqdm(loader, desc=f"Train h={horizon_steps}", disable=local_rank != 0)
    for inputs, targets in progress:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        loss = wrapper(
            inputs=inputs,
            targets=targets,
            horizon_steps=horizon_steps,
            solver_steps=solver_steps,
            num_ensemble=num_ensemble
        )

        loss.backward()
        optimizer.step()

        batch_size = inputs.shape[0]
        loss_sum += loss.detach().to(torch.float64) * batch_size
        sample_sum += batch_size

    all_reduce_sum(loss_sum, distributed)
    all_reduce_sum(sample_sum, distributed)
    return (loss_sum / sample_sum.clamp_min(1.0)).item()


@torch.no_grad()
def evaluate(
    wrapper,
    loader,
    horizon_steps,
    solver_steps,
    num_ensemble,
    device,
    local_rank,
    distributed,
    desc,
):
    wrapper.eval()
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    sample_sum = torch.zeros(1, device=device, dtype=torch.float64)

    progress = tqdm(loader, desc=desc, disable=local_rank != 0)
    for inputs, targets in progress:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        loss = wrapper(
            inputs=inputs,
            targets=targets,
            horizon_steps=horizon_steps,
            solver_steps=solver_steps,
            num_ensemble=num_ensemble
        )

        batch_size = inputs.shape[0]
        loss_sum += loss.detach().to(torch.float64) * batch_size
        sample_sum += batch_size

    all_reduce_sum(loss_sum, distributed)
    all_reduce_sum(sample_sum, distributed)
    return (loss_sum / sample_sum.clamp_min(1.0)).item()


def main():
    args = get_args()
    stage_steps, epochs_per_stage = parse_stage_schedule(args)
    set_seed(args.seed)

    distributed, local_rank, device, world_size = init_runtime()
    primary = not distributed or dist.get_rank() == 0

    timestamp = [datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") if primary else None]
    if distributed:
        dist.broadcast_object_list(timestamp, src=0, device=device)
    run_name = f"{args.selected_model}_{args.selected_precond}_finetune_curriculum_{timestamp[0]}"
    setup_logging(args, run_name, primary)

    if primary:
        logging.info("world_size=%s", world_size)
        logging.info("device=%s", device)

    model = build_model().to(device)
    load_weights_into_model(model, args.pretrained_path)

    crps_loss = KernelCRPSLoss(
        ensemble_size=args.num_ensemble,
        alpha=args.crps_alpha,
    ).to(device)

    wrapper = RolloutLossWrapper(model, crps_loss).to(device)

    if distributed:
        wrapper = torch.nn.parallel.DistributedDataParallel(
            wrapper,
            device_ids=[local_rank],
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(
        wrapper.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if primary:
        total_params = sum(param.numel() for param in unwrap_model(wrapper).model.parameters())
        trainable_params = sum(
            param.numel() for param in unwrap_model(wrapper).model.parameters() if param.requires_grad
        )
        logging.info("total_params=%.2fM", total_params / 1e6)
        logging.info("trainable_params=%.2fM", trainable_params / 1e6)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    global_epoch = 0
    final_stage_best_path = None
    final_horizon = stage_steps[-1]

    for stage_idx, (horizon_steps, stage_epochs) in enumerate(zip(stage_steps, epochs_per_stage), start=1):
        if primary:
            logging.info("=" * 72)
            logging.info(
                "Stage %d/%d | multi_steps_finetune=%d | n_iter=%d | epochs=%d",
                stage_idx,
                len(stage_steps),
                horizon_steps,
                horizon_steps,
                stage_epochs,
            )
            logging.info("=" * 72)

        train_loader, valid_loader, train_sampler, valid_sampler = build_stage_loaders(
            args=args,
            horizon_steps=horizon_steps,
            distributed=distributed,
        )

        stage_best_val = float("inf")
        stage_best_path = os.path.join(
            args.checkpoint_dir,
            f"{run_name}_stage{stage_idx}_h{horizon_steps}_best.pth",
        )

        for epoch_in_stage in range(stage_epochs):
            if distributed and train_sampler is not None:
                train_sampler.set_epoch(global_epoch)
            if distributed and valid_sampler is not None:
                valid_sampler.set_epoch(global_epoch)

            train_loss = train_one_epoch(
                wrapper=wrapper,
                loader=train_loader,
                optimizer=optimizer,
                horizon_steps=horizon_steps,
                solver_steps=args.num_steps,
                num_ensemble=args.num_ensemble,
                device=device,
                local_rank=local_rank,
                distributed=distributed
            )

            val_loss = evaluate(
                wrapper=wrapper,
                loader=valid_loader,
                horizon_steps=horizon_steps,
                solver_steps=args.num_steps,
                num_ensemble=args.num_ensemble,
                device=device,
                local_rank=local_rank,
                distributed=distributed,
                desc=f"Val h={horizon_steps}",
            )

            if primary:
                logging.info(
                    "stage=%d epoch=%d/%d global_epoch=%d horizon=%d train_loss=%.7f val_loss=%.7f",
                    stage_idx,
                    epoch_in_stage + 1,
                    stage_epochs,
                    global_epoch + 1,
                    horizon_steps,
                    train_loss,
                    val_loss,
                )
                if val_loss < stage_best_val:
                    stage_best_val = val_loss
                    save_checkpoint(wrapper, stage_best_path)
                    logging.info(
                        "new_stage_best stage=%d horizon=%d val_loss=%.7f path=%s",
                        stage_idx,
                        horizon_steps,
                        val_loss,
                        stage_best_path,
                    )

            global_epoch += 1

        if distributed:
            dist.barrier()

        load_weights_into_model(wrapper, stage_best_path)
        final_stage_best_path = stage_best_path

        if primary:
            logging.info(
                "loaded_stage_best stage=%d horizon=%d path=%s",
                stage_idx,
                horizon_steps,
                stage_best_path,
            )

        if distributed:
            dist.barrier()

    test_loader, test_sampler = build_test_loader(
        args=args,
        horizon_steps=final_horizon,
        distributed=distributed,
    )
    if distributed and test_sampler is not None:
        test_sampler.set_epoch(0)

    test_loss = evaluate(
        wrapper=wrapper,
        loader=test_loader,
        horizon_steps=final_horizon,
        solver_steps=args.num_steps,
        num_ensemble=args.num_ensemble,
        device=device,
        local_rank=local_rank,
        distributed=distributed,
        desc=f"Test h={final_horizon}",
    )

    final_model_path = os.path.join(args.checkpoint_dir, f"{run_name}_final.pth")
    if primary:
        save_checkpoint(wrapper, final_model_path)
        logging.info("final_stage_best_path=%s", final_stage_best_path)
        logging.info("saved_final_model path=%s", final_model_path)
        logging.info("test_loss_h%d=%.7f", final_horizon, test_loss)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
