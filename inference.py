"""Generate a Tyche ensemble from an initial condition in an HDF5 file."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from generating.precond import MeanFlowPrecond
from generating.sampler import meanflow_sample
from models import Tyche
from models.Tyche import create_tyche_model_configs
from models.checkpoint import load_backbone_weights


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", "--checkpoint-path", type=Path, required=True)
    parser.add_argument("--input-file", "--test-file", type=Path, required=True)
    parser.add_argument("--mean-path", type=Path, default="data/mean.npy")
    parser.add_argument("--std-path", type=Path, default="data/std.npy")
    parser.add_argument("--forecast-steps", type=int, default=1, help="Number of 6-hour forecasts")
    parser.add_argument("--num-members", type=int, default=2)
    parser.add_argument("--sampling-steps", type=int, default=1, help="MeanFlow solver steps per forecast")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default="runs/inference/forecast.h5")
    return parser


def validate_args(parser, args):
    if args.initial_index < 0 or min(args.forecast_steps, args.num_members, args.sampling_steps) < 1:
        parser.error("Initial index must be non-negative, and forecast steps, members, and sampling steps must be positive.")
    if args.output.suffix not in (".h5", ".hdf5"):
        parser.error("Output must be an HDF5 file with a .h5 or .hdf5 extension.")
    if args.output.resolve() in (args.input_file.resolve(), args.checkpoint.resolve()):
        parser.error("Output must be separate from the input file and checkpoint.")


def get_args():
    parser = build_parser(__doc__)
    parser.add_argument("--initial-index", type=int, default=0, help="Zero-based frame index")
    args = parser.parse_args()
    validate_args(parser, args)
    return args


def read_fields(path, start, stop, channels, height, width):
    with h5py.File(path, "r") as handle:
        fields = handle["fields"]
        if fields.ndim != 4 or fields.shape[1] != channels or fields.shape[2] < height or fields.shape[3] < width:
            raise ValueError(f"Expected fields of shape [time, {channels}, >={height}, >={width}], got {fields.shape}.")
        if not 0 <= start < stop <= fields.shape[0]:
            raise ValueError(f"Requested frames {start}–{stop - 1} from a file with {fields.shape[0]} frames.")
        raw = fields[start:stop, :, :height, :width]
    return np.where(np.isnan(raw), 0.0, raw)


def load_condition(args, channels, height, width):
    mean = np.load(args.mean_path, allow_pickle=False).reshape(channels, 1, 1)
    std = np.load(args.std_path, allow_pickle=False).reshape(channels, 1, 1)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Channel statistics must be finite and standard deviations must be positive.")

    raw = read_fields(args.input_file, args.initial_index, args.initial_index + 1, channels, height, width)[0]
    normalized = ((raw - mean) / std).astype(np.float32, copy=False)
    if not np.isfinite(normalized).all():
        raise ValueError("The normalized initial condition contains non-finite values.")
    return torch.from_numpy(normalized), raw, mean, std


@torch.inference_mode()
def write_forecast(args, model, condition, raw_condition, mean, std, *, truth=None, metadata=None):
    device = next(model.parameters()).device
    state = condition.unsqueeze(0).repeat(args.num_members, 1, 1, 1).to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, prefix=".tyche-inference-", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with h5py.File(temp_path, "w") as output:
            output.attrs["initial_index"] = args.initial_index
            output.attrs["sampling_steps"] = args.sampling_steps
            output.attrs["seed"] = args.seed
            output.attrs["predicted_axes"] = "member,lead_time,channel,latitude,longitude"
            if metadata is not None:
                output.attrs.update(metadata)
            output.create_dataset("input", data=raw_condition, dtype="f4")
            output.create_dataset("lead_hours", data=6 * np.arange(1, args.forecast_steps + 1))
            if truth is not None:
                output.create_dataset("true", data=truth, dtype="f4", chunks=(1, *condition.shape))
            predicted = output.create_dataset(
                "predicted", (args.num_members, args.forecast_steps, *condition.shape),
                dtype="f4", chunks=(1, 1, *condition.shape),
            )
            predicted_mean = output.create_dataset(
                "predicted_mean", (args.forecast_steps, *condition.shape),
                dtype="f4", chunks=(1, *condition.shape),
            )
            for step in range(args.forecast_steps):
                latents = torch.randn(state.shape, dtype=state.dtype, device=device, generator=rng)
                state = meanflow_sample(model, latents, state, num_steps=args.sampling_steps)
                physical = (state.cpu().numpy() * std + mean).astype(np.float32, copy=False)
                if not np.isfinite(physical).all():
                    raise FloatingPointError(f"Non-finite forecast at lead time {6 * (step + 1)} hours.")
                predicted[:, step] = physical
                predicted_mean[step] = physical.mean(axis=0, dtype=np.float64)
        temp_path.replace(args.output)
    finally:
        temp_path.unlink(missing_ok=True)


def run_forecast(args, *, include_truth=False, metadata=None):
    config = create_tyche_model_configs()["tyche-b"]
    condition, raw, mean, std = load_condition(args, config["in_channels"], *config["img_resolution"])
    truth = None
    if include_truth:
        start = args.initial_index + 1
        truth = read_fields(args.input_file, start, start + args.forecast_steps, *condition.shape)
        if not np.isfinite(truth).all():
            raise ValueError("The verification fields contain non-finite values.")
    backbone = Tyche(**config)
    load_backbone_weights(backbone, args.checkpoint)
    model = MeanFlowPrecond(backbone).to(args.device).eval()
    write_forecast(args, model, condition, raw, mean, std, truth=truth, metadata=metadata)
    print(f"Saved {args.num_members} members through {args.forecast_steps * 6} hours to {args.output}")


def main():
    run_forecast(get_args())


if __name__ == "__main__":
    main()
