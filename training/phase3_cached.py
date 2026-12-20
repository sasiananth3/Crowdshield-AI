"""Train a spatial density head from the Phase 2 feature cache."""

import copy

import numpy as np
import torch
from torch import nn

from ml.phase3 import density_head
from training.cached_density import load


@torch.no_grad()
def counts(model, x, ids):
    model.eval()
    return np.concatenate(
        [
            model(x[idx].float().movedim(-1, 1)).sum((1, 2, 3)).numpy()
            for idx in np.array_split(ids, max(1, len(ids) // 8))
        ]
    )


def train(
    data,
    ids,
    val,
    seed,
    limit=200,
    *,
    loss_fn=None,
    sizes=(12, 16, 20),
    save_validation=True,
):
    x, y, truth = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = density_head().to(memory_format=torch.channels_last)
    nn.init.constant_(model[-2].bias, -4)
    avg = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200, eta_min=0.00002)
    best = float("inf")
    chosen = 0
    for epoch in range(1, limit + 1):
        for batch in np.array_split(rng.permutation(ids), len(ids) // 32):
            size = int(rng.choice(sizes))
            r = (
                rng.integers(0, 49 - size, (len(batch), 1, 1))
                + np.arange(size)[None, :, None]
            )
            c = rng.integers(0, 65 - size, (len(batch), 1, 1)) + np.arange(size)
            idx = (batch[:, None, None], r, c)
            inputs = x[idx].float().movedim(-1, 1)
            target = y[idx]
            if rng.random() < 0.5:
                inputs = inputs.flip(-1)
                target = target.flip(-1)
            pred = model(inputs).squeeze(1)
            diff = pred - target
            if loss_fn is None:
                loss = diff.square().mean() + 0.05 * diff.mean((1, 2)).abs().mean()
            else:
                loss = loss_fn(diff)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(avg.parameters(), model.parameters()):
                    a.lerp_(b, 0.04)
                for a, b in zip(avg.buffers(), model.buffers()):
                    a.copy_(b)
        sched.step()
        if val is not None and epoch % 5 == 0:
            mae = float(np.abs(counts(avg, x, val) - truth[val]).mean())
            print(seed, epoch, mae, flush=True)
            if mae < best:
                best, chosen = mae, epoch
                if save_validation:
                    torch.save(avg.state_dict(), f"runtime/val-{seed}.pt")
            elif epoch - chosen >= 25:
                break
    return avg, chosen, best


def main():
    torch.set_num_threads(1)
    data = load("train_data", 400)
    order = np.random.default_rng(42).permutation(400)
    for seed in (42, 43, 44):
        _, epochs, mae = train(data, order[80:], order[:80], seed)
        if not epochs:
            raise ValueError("Invalid validation score")
        model, _, _ = train(data, np.arange(400), None, seed, epochs)
        torch.save(
            {
                "head": model.state_dict(),
                "epochs": epochs,
                "validation_mae": mae,
                "seed": seed,
            },
            f"runtime/spatial-{seed}.pt",
        )
        print("refit", seed, epochs, flush=True)


if __name__ == "__main__":
    main()
