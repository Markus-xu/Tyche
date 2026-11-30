"""Forecast a typhoon case and save fields aligned with the verifying weather fields."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inference import build_parser, run_forecast, validate_args


def parse_utc_time(value):
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use an ISO 8601 timestamp such as 2023-07-16T00:00:00Z.") from error
    if timestamp.utcoffset() is None:
        raise argparse.ArgumentTypeError("Include Z or an explicit UTC offset in the timestamp.")
    return timestamp.astimezone(timezone.utc)


def main():
    parser = build_parser(__doc__)
    parser.set_defaults(forecast_steps=30, output=Path("runs/inference/typhoon.h5"))
    parser.add_argument("--data-start-time", type=parse_utc_time, required=True, help="Timestamp of HDF5 frame zero")
    parser.add_argument("--initial-time", type=parse_utc_time, required=True, help="Forecast initialization timestamp")
    args = parser.parse_args()

    args.initial_index, remainder = divmod(args.initial_time - args.data_start_time, timedelta(hours=6))
    if args.initial_index < 0 or remainder:
        parser.error("Initial time must fall on the input file's six-hour grid on or after its start time.")
    validate_args(parser, args)

    metadata = {
        "data_start_time_utc": args.data_start_time.isoformat(),
        "initial_time_utc": args.initial_time.isoformat(),
    }
    run_forecast(args, include_truth=True, metadata=metadata)


if __name__ == "__main__":
    main()
