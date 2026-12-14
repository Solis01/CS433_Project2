"""Match E1b's penalty to the weighted E2 loss at the first epoch scale."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--ft-epoch-one", type=Path, required=True)
    parser.add_argument("--kd-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with args.kd_metrics.open(newline="") as file:
        losses = [float(row["train_kd_epoch"]) for row in csv.DictReader(file)
                  if row["epoch"] == "0" and row["train_kd_epoch"]]
    if len(losses) != 1 or not math.isfinite(losses[0]) or losses[0] <= 0:
        raise ValueError("Expected one positive, finite E2 distillation loss for epoch 0.")

    os.environ.setdefault("STORM_NATIVE_OPS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "storm"))
    import torch
    from sgmse.model import DiscriminativeModel

    initial = DiscriminativeModel.load_from_checkpoint(
        str(args.initial), map_location="cpu", base_dir="", num_workers=0,
    )
    if initial._error_loading_ema:
        raise ValueError("Expected the same pretrained EMA used by P0.")
    initial.ema.copy_to(initial.parameters())
    raw_ft = torch.load(args.ft_epoch_one, map_location="cpu")["state_dict"]
    with torch.no_grad():
        distance = sum((p.double() - raw_ft[name].double()).square().sum().item()
                       for name, p in initial.named_parameters() if p.requires_grad)
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError(f"Expected nonzero finite E1 starting-point distance, got {distance}")
    coefficient = 0.25 * losses[0] / distance
    result = {
        "lambda": coefficient,
        "kd_epoch_zero_loss": losses[0],
        "weighted_kd_epoch_zero_loss": 0.25 * losses[0],
        "ft_epoch_zero_squared_distance": distance,
        "pretrained_checkpoint": str(args.initial.resolve()),
        "ft_checkpoint": str(args.ft_epoch_one.resolve()),
        "kd_metrics": str(args.kd_metrics.resolve()),
    }
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"L2-SP lambda: {coefficient:.8g}")


if __name__ == "__main__":
    main()
