"""Recreate Phase 3 training-only heads before Phase 5 validation."""

import argparse

import torch

from training.cached_density import load
from training.phase3_cached import train
from training.phase5 import SEEDS, split

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load("train_data", 400)
    ids, val = split()
    for seed in SEEDS if args.seed is None else [args.seed]:
        _, epoch, mae = train(data, ids, val, seed)
        if epoch == 0:
            raise RuntimeError("No validation checkpoint")
        print(seed, epoch, mae)
