"""Fine-tune MobileNetV2 using train-only warm starts and native validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.density import DensityNet
from ml.native import native
from ml.phase3 import density_head
from training.train_density_v2 import crop_sample, discover, read_data


def initialize(weights, blocks, device):
    if not 1 <= blocks <= 14:
        raise ValueError("Choose between 1 and 14 MobileNetV2 blocks")
    net = DensityNet()
    net.load_state_dict(
        torch.load("models/density.pt", map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    )
    net.head = density_head()
    net.head.load_state_dict(weights)
    net.backbone.requires_grad_(False)
    net.backbone[-blocks:].requires_grad_(True)
    # Preserve running statistics learned on whole frames during patch training.
    return net.eval().to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def validate(net, rows, device):
    errors = []
    for _, rgb, points in rows:
        image = native(rgb)[None].to(device)
        errors.append(abs(net(image).sum().item() - len(points)))
    return float(np.mean(errors))


def fit(rows, val, weights, args, epochs, lr_history=None):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    net = initialize(weights, args.blocks, args.device)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in net.backbone.parameters() if p.requires_grad],
                "lr": args.lr / 10,
            },
            {"params": net.head.parameters(), "lr": args.lr},
        ],
        weight_decay=0.001,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )
    best = float("inf")
    chosen = 0
    history = []
    for epoch in range(1, epochs + 1):
        if lr_history is not None:
            for group, lr in zip(optimizer.param_groups, lr_history[epoch - 1]):
                group["lr"] = lr
        history.append([group["lr"] for group in optimizer.param_groups])
        order = rng.permutation(len(rows))
        for i in range(0, len(rows), args.batch_size):
            size = int(rng.choice([192, 224, 256, 288, 320]))
            batch = [
                crop_sample(*rows[j][1:], rng, size=size)
                for j in order[i : i + args.batch_size]
            ]
            images = torch.stack([b[0] for b in batch]).to(
                args.device, memory_format=torch.channels_last
            )
            target = torch.stack([b[1] for b in batch]).to(args.device)
            optimizer.zero_grad(set_to_none=True)
            diff = net(images) - target
            loss = diff.square().mean() + 0.05 * diff.mean((1, 2, 3)).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        print("epoch", epoch, "loss", loss.item(), flush=True)
        if val and (epoch % args.interval == 0 or epoch == epochs):
            mae = validate(net, val, args.device)
            print("validation", epoch, mae, flush=True)
            scheduler.step(mae)
            if mae < best:
                best, chosen = mae, epoch
            elif epoch - chosen >= args.patience:
                break
    return net, chosen, best, history


def run(args):
    torch.set_num_threads(args.threads)
    if min(args.epochs, args.patience, args.interval, args.batch_size, args.lr) <= 0:
        raise ValueError("Expected positive training parameters")
    rows = read_data(discover(Path("data/raw/ShanghaiTech")) / "train_data")
    if len(rows) != 400:
        raise ValueError("Expected 400 Part B training images")
    order = np.random.default_rng(42).permutation(400)

    def get(name):
        return torch.load(
            f"runtime/{name}-{args.seed}.pt", map_location="cpu", weights_only=True
        )

    _, chosen, mae, history = fit(
        [rows[i] for i in order[80:]],
        [rows[i] for i in order[:80]],
        get("val"),
        args,
        args.epochs,
    )
    if not chosen:
        raise ValueError("No valid validation epoch")
    net, _, _, _ = fit(rows, [], get("spatial")["head"], args, chosen, history)
    meta = dict(
        inference_mode="phase3",
        seed=args.seed,
        epochs=chosen,
        validation_mae=mae,
        train_images=400,
        blocks=args.blocks,
        learning_rates=history[:chosen],
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save({"state_dict": net.cpu().state_dict(), "metadata": meta}, args.output)
    print(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("models/finetuned.pt"))
    run(p.parse_args())
