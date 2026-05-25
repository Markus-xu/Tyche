import os
import argparse

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from models import *
from generating.precond import *
from generating.sampler import *
from dataloader_api.dataloader import *


# HDF5 file locking often fails on network/FUSE-backed filesystems.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_args():
    parser = argparse.ArgumentParser("tyche_ensemble_forecast_inference_multi_ic_24hour")
    parser.add_argument("--selected-model", default="tyche", type=str)
    parser.add_argument("--selected-precond", default="MeanFlow", type=str)
    parser.add_argument("--num-steps", default=1, type=int)
    parser.add_argument("--num-ensemble", default=20, type=int)
    parser.add_argument("--n-iter", default=60, type=int)
    parser.add_argument(
        "--checkpoint-path",
        default="./checkpoints/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--test-file",
        default="./data/test/2020.h5",
        type=str
    )
    parser.add_argument(
        "--results-dir",
        default="./results",
        type=str
    )
    parser.add_argument(
        "--ic-stride",
        default=2,
        type=int
    )
    parser.add_argument(
        "--max-initial-conditions",
        default=50,
        type=int
    )
    parser.add_argument(
        "--ic-batch-size",
        default=4,
        type=int
    )
    return parser.parse_args()


def build_model(args):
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

    if args.selected_precond == "EDM":
        model = EDMPrecond(model=net, sigma_data=1, sigma_min=0.02, sigma_max=88)
    elif args.selected_precond == "Trig":
        model = PassPrecond(model=net)
    elif args.selected_precond == "SCM":
        model = PassPrecond(model=net)
    elif args.selected_precond == "MeanFlow":
        model = MeanFlowPrecond(model=net)
    else:
        raise ValueError(f"Unknown precond name: {args.selected_precond}")

    print(args.checkpoint_path)
    state_dict = torch.load(args.checkpoint_path, weights_only=True, map_location=device)
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            new_state_dict[key[7:]] = value
        else:
            new_state_dict[key] = value

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model


class GetTestDataset(Dataset):
    def __init__(self, params, file_path):
        self.params = params
        self.file_path = file_path
        self.in_channels = np.array(params.in_channels)

        self.means = self._prepare_stats_array(params.global_means_path)
        self.stds = self._prepare_stats_array(params.global_stds_path)

        self._file = h5py.File(self.file_path, "r")
        self.data_handle = self._file["fields"]

        self.start_offset = 2
        self.stride = 1

        total_raw_samples = self.data_handle.shape[0]
        self.n_samples = (
            total_raw_samples - self.start_offset + self.stride - 1
        ) // self.stride


    def __len__(self):
        return self.n_samples

    def _prepare_stats_array(self, path):
        stats = np.load(path).astype(np.float32, copy=False)

        while stats.ndim > 4 and stats.shape[0] == 1:
            stats = np.squeeze(stats, axis=0)

        if stats.ndim == 2:
            stats = stats[:, :, np.newaxis, np.newaxis]
        elif stats.ndim == 3:
            stats = stats[:, :, :, np.newaxis]
        elif stats.ndim != 4:
            raise ValueError(
                f"Expected stats array from {path} to be 2D/3D/4D, got shape {stats.shape}"
            )

        return stats[:, self.in_channels, :, :]

    def _process_data(self, data):
        data = np.nan_to_num(data, nan=0.0)
        if self.params.normalize:
            data = (data - self.means) / self.stds
        return torch.as_tensor(data, dtype=torch.float32)

    def __getitem__(self, idx):
        actual_idx = self.start_offset + (idx * self.stride)
        data = self.data_handle[actual_idx : actual_idx + 1, self.in_channels, :120, :240]
        processed_data = self._process_data(data)
        return processed_data.squeeze(0)

    def _get_actual_indices(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        return self.start_offset + (indices * self.stride)

    def get_processed_batch(self, indices):
        actual_indices = self._get_actual_indices(indices)
        batch_data = self.data_handle[actual_indices, :, :120, :240][:, self.in_channels]
        return self._process_data(batch_data)

    def get_truth_targets(self, start_indices, save_step_indices):
        actual_start_indices = self._get_actual_indices(start_indices)
        save_offsets = np.asarray(save_step_indices, dtype=np.int64) + 1

        targets = []
        for actual_start in actual_start_indices.tolist():
            truth_indices = actual_start + save_offsets
            truth_data = self.data_handle[truth_indices, :, :120, :240][:, self.in_channels]
            targets.append(self._process_data(truth_data))

        return torch.stack(targets, dim=0)

    def close(self):
        self._file.close()


def get_initial_indices(total_samples, n_iter, ic_stride, max_initial_conditions):
    max_start_idx_exclusive = total_samples - n_iter
    if max_start_idx_exclusive <= 0:
        raise ValueError(
            f"6hour {total_samples} can not support n_iter={n_iter} multi-step inference."
        )

    initial_indices = list(range(0, max_start_idx_exclusive, ic_stride))
    if max_initial_conditions > 0:
        initial_indices = initial_indices[:max_initial_conditions]

    if not initial_indices:
        raise ValueError("have no available initial conditions, please check ic_stride / max_initial_conditions / n_iter.")

    return initial_indices


def get_save_step_indices(n_iter, start_step=4, stride=4):
    if start_step <= 0:
        raise ValueError("start_step must be >= 1.")
    if stride <= 0:
        raise ValueError("stride must be >= 1.")

    step_indices = list(range(start_step - 1, n_iter, stride))
    if not step_indices:
        raise ValueError(
            f"n_iter={n_iter} have no available steps to save, please check start_step={start_step}, stride={stride}。"
        )
    return step_indices


def sample_one_step(sampler_fn, args, latents, condition):
    if args.selected_precond == "EDM":
        return sampler_fn.edm_sampler(
            latents=latents,
            condition=condition,
            denoise_dtype=torch.float32,
            num_steps=args.num_steps,
            sigma_min=0.02,
            sigma_max=88.0,
        )
    if args.selected_precond == "Trig":
        return sampler_fn.dpm_solver_2s(
            latents=latents,
            condition=condition,
            denoise_dtype=torch.float32,
            num_steps=args.num_steps,
            sigma_min=0.02,
            sigma_max=88.0,
        )
    if args.selected_precond == "SCM":
        return sampler_fn.scm_solver(
            latents=latents,
            condition=condition,
            denoise_dtype=torch.float32,
            num_steps=args.num_steps,
            sigma_min=0.02,
            sigma_max=88.0,
        )
    if args.selected_precond == "MeanFlow":
        return sampler_fn.meanflow_sampler(
            latents=latents,
            condition=condition,
            denoise_dtype=torch.float32,
            num_steps=args.num_steps,
        )
    raise ValueError(f"Unknown precond name: {args.selected_precond}")


def create_result_file(
    result_path,
    args,
    n_initial_conditions,
    num_saved_steps,
    num_variables,
    dx,
    dy,
    start_indices,
    save_step_indices,
):
    result_file = h5py.File(result_path, "w")
    result_file.attrs["selected_model"] = args.selected_model
    result_file.attrs["selected_precond"] = args.selected_precond
    result_file.attrs["num_steps"] = args.num_steps
    result_file.attrs["num_ensemble"] = args.num_ensemble
    result_file.attrs["n_iter"] = args.n_iter
    result_file.attrs["ic_stride"] = args.ic_stride
    result_file.attrs["max_initial_conditions"] = args.max_initial_conditions
    result_file.attrs["ic_batch_size"] = args.ic_batch_size
    result_file.attrs["checkpoint_path"] = args.checkpoint_path

    result_file.create_dataset(
        "start_indices",
        data=np.asarray(start_indices, dtype=np.int64),
    )
    result_file.create_dataset(
        "save_step_indices",
        data=np.asarray(save_step_indices, dtype=np.int64),
    )
    result_file.create_dataset(
        "inputs",
        shape=(n_initial_conditions, num_variables, dx, dy),
        dtype=np.float32,
    )
    result_file.create_dataset(
        "true",
        shape=(n_initial_conditions, num_saved_steps, num_variables, dx, dy),
        dtype=np.float32,
    )
    result_file.create_dataset(
        "predicted",
        shape=(
            n_initial_conditions,
            args.num_ensemble,
            num_saved_steps,
            num_variables,
            dx,
            dy,
        ),
        dtype=np.float32,
    )
    result_file.create_dataset(
        "predicted_mean",
        shape=(n_initial_conditions, num_saved_steps, num_variables, dx, dy),
        dtype=np.float32,
    )
    return result_file


def run_multi_ic_inference_streaming(
    model,
    args,
    test_dataset,
    start_indices,
    save_step_indices,
    result_file,
):
    sampler_fn = DiffusionSampler(model)

    n_samples = len(start_indices)
    n_ens = args.num_ensemble
    n_iter = args.n_iter
    ic_batch_size = max(1, args.ic_batch_size)
    num_ic_batches = (n_samples + ic_batch_size - 1) // ic_batch_size
    save_step_index_set = set(save_step_indices)
    predicted_ds = result_file["predicted"]
    predicted_mean_ds = result_file["predicted_mean"]
    inputs_ds = result_file["inputs"]
    true_ds = result_file["true"]

    with torch.no_grad():
        for batch_idx, start in enumerate(range(0, n_samples, ic_batch_size), start=1):
            end = min(start + ic_batch_size, n_samples)
            batch_start_indices = start_indices[start:end]
            batch_inputs_cpu = test_dataset.get_processed_batch(batch_start_indices)
            batch_true_cpu = test_dataset.get_truth_targets(
                batch_start_indices,
                save_step_indices,
            )

            inputs_ds[start:end] = batch_inputs_cpu.numpy()
            true_ds[start:end] = batch_true_cpu.numpy()
            batch_inputs = batch_inputs_cpu.to(device)
            del batch_true_cpu
            del batch_inputs_cpu

            batch_n = batch_inputs.shape[0]
            num_variables = batch_inputs.shape[1]
            dx = batch_inputs.shape[2]
            dy = batch_inputs.shape[3]

            condition = batch_inputs.repeat_interleave(n_ens, dim=0)
            latent_shape = (batch_n * n_ens, num_variables, dx, dy)
            saved_step_cursor = 0

            step_iterator = tqdm(
                range(n_iter),
                desc=f"IC batch {batch_idx}/{num_ic_batches}",
            )
            for step_idx in step_iterator:
                latents = torch.randn(latent_shape, device=device)
                predicted = sample_one_step(sampler_fn, args, latents, condition)
                if step_idx in save_step_index_set:
                    predicted_cpu = predicted.view(
                        batch_n, n_ens, num_variables, dx, dy
                    ).detach().cpu()
                    predicted_ds[start:end, :, saved_step_cursor] = predicted_cpu.numpy()
                    predicted_mean_cpu = predicted_cpu.mean(dim=1)
                    predicted_mean_ds[start:end, saved_step_cursor] = (
                        predicted_mean_cpu.numpy()
                    )
                    del predicted_mean_cpu
                    del predicted_cpu
                    saved_step_cursor += 1
                condition = predicted.view(-1, num_variables, dx, dy)

            result_file.flush()


def main():
    args = get_args()
    print(args)

    model = build_model(args)

    params = DataLoaderParams()
    test_dataset = GetTestDataset(params, args.test_file)
    start_indices = get_initial_indices(
        total_samples=len(test_dataset),
        n_iter=args.n_iter,
        ic_stride=args.ic_stride,
        max_initial_conditions=args.max_initial_conditions,
    )
    save_step_indices = get_save_step_indices(args.n_iter, start_step=4, stride=4)

    num_initial_conditions = len(start_indices)
    num_saved_steps = len(save_step_indices)
    num_variables = len(params.in_channels)
    dx = 120
    dy = 240

    print(f"number of initial conditions used: {num_initial_conditions}")
    print(f"initial condition indices: {start_indices[:10]}{' ...' if len(start_indices) > 10 else ''}")
    print(
        "saved forecast steps (1-based): "
        f"{[step_idx + 1 for step_idx in save_step_indices]}"
    )
    print(f"inputs shape: {(num_initial_conditions, num_variables, dx, dy)}")
    print(
        "true shape: "
        f"{(num_initial_conditions, num_saved_steps, num_variables, dx, dy)}"
    )

    os.makedirs(args.results_dir, exist_ok=True)
    result_path = os.path.join(
        args.results_dir,
        (
            f"results_Tyche_{args.selected_model}_{args.selected_precond}_"
            f"{args.num_ensemble}ensemble_{args.n_iter}iter_{args.num_steps}step_"
            f"{num_initial_conditions}ic_stride{args.ic_stride}_{args.num_ensemble}member_24h_"
            f"{num_saved_steps}days.h5"
        ),
    )

    result_file = create_result_file(
        result_path=result_path,
        args=args,
        n_initial_conditions=num_initial_conditions,
        num_saved_steps=num_saved_steps,
        num_variables=num_variables,
        dx=dx,
        dy=dy,
        start_indices=start_indices,
        save_step_indices=save_step_indices,
    )
    try:
        run_multi_ic_inference_streaming(
            model=model,
            args=args,
            test_dataset=test_dataset,
            start_indices=start_indices,
            save_step_indices=save_step_indices,
            result_file=result_file,
        )
    finally:
        result_file.close()
        test_dataset.close()

    print(
        "predicted shape: "
        f"{(num_initial_conditions, args.num_ensemble, num_saved_steps, num_variables, dx, dy)}"
    )
    print(
        "predicted_mean shape: "
        f"{(num_initial_conditions, num_saved_steps, num_variables, dx, dy)}"
    )
    print(f"results saved to: {result_path}")


if __name__ == "__main__":
    main()
