"""Reproducible Phase 4 multi-scale crowd counting cache, ablation, and training.

Preserves Phase 3 (`models/density.pt`, `models/spatial.pt`) untouched and runs
controlled ablations on the exact same ShanghaiTech Part B 320/80 train-val split
and 316-image official test split.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from torch import nn

from ml.native import native
from ml.phase4 import (
    BACKBONE_SPECS,
    FeaturePyramidExtractor,
    MultiScaleDensityHead,
    multiscale_density_loss,
)
from training.train_density_v2 import discover


def load_part_b_samples(split: str):
    directory = discover(Path("data/raw/ShanghaiTech")) / split
    files = sorted((directory / "images").glob("*.jpg"))
    expected = 400 if split == "train_data" else 316
    if len(files) != expected:
        raise ValueError(f"Expected {expected} images in {split}, found {len(files)}")
    for path in files:
        points = loadmat(directory / "ground_truth" / ("GT_" + path.stem + ".mat"))[
            "image_info"
        ][0, 0][0, 0][0]
        yield path.stem, np.array(Image.open(path).convert("RGB")), np.asarray(points, dtype=np.float32)


def make_density_target(points: np.ndarray, h: int, w: int, stride: int, sigma: float) -> np.ndarray:
    grid = np.zeros((h, w), dtype=np.float32)
    if len(points) > 0:
        x = (points[:, 0] / stride).astype(int).clip(0, w - 1)
        y = (points[:, 1] / stride).astype(int).clip(0, h - 1)
        np.add.at(grid, (y, x), 1.0)
    return gaussian_filter(grid, sigma=sigma, mode="reflect").astype(np.float32)


def cache_dir(backbone: str, split: str) -> Path:
    return Path("runtime") / "cache_p4" / backbone / split


@torch.inference_mode()
def cache_features(backbone: str, split: str, threads: int = 8, sigma: float = 1.5, force: bool = False):
    torch.set_num_threads(threads)
    out = cache_dir(backbone, split)
    expected = 400 if split == "train_data" else 316
    if not force and out.exists() and len(list(out.glob("*.pt"))) == expected:
        print(f"[cache] {backbone}/{split} already complete ({expected} files)", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    extractor = FeaturePyramidExtractor(backbone, pretrained=True)
    use_cl = backbone in ("mobilenet_v2", "mobilenet_v3_large", "vgg16_bn")
    if use_cl:
        extractor = extractor.to(memory_format=torch.channels_last)
    out_stride = BACKBONE_SPECS[backbone]["out_stride"]

    t0 = time.perf_counter()
    for i, (stem, rgb, pts) in enumerate(load_part_b_samples(split)):
        target_path = out / f"{i:03d}.pt"
        if not force and target_path.exists():
            continue
        x = native(rgb)[None]
        if use_cl:
            x = x.to(memory_format=torch.channels_last)
        f1, f2, f3 = extractor(x)
        h, w = rgb.shape[0] // out_stride, rgb.shape[1] // out_stride
        if backbone == "vgg16_bn":
            # Keep raw shapes: f1 is stride-4, f2 stride-8, f3 stride-16.
            # Save target at f2 (stride-8) size to keep memory bounded.
            gt = make_density_target(pts, f2.shape[-2], f2.shape[-1], 8, sigma)
        else:
            gt = make_density_target(pts, h, w, out_stride, sigma)
        torch.save(
            {
                "f1": f1[0].contiguous().half(),
                "f2": f2[0].contiguous().half(),
                "f3": f3[0].contiguous().half(),
                "y": torch.from_numpy(gt),
                "count": int(len(pts)),
                "stem": stem,
            },
            target_path,
        )
        if (i + 1) % 50 == 0 or i == expected - 1:
            elapsed = time.perf_counter() - t0
            print(f"[cache] {backbone}/{split}: {i+1}/{expected} ({elapsed:.1f}s)", flush=True)


def load_cached(backbone: str, split: str, sigma: float | None = None):
    directory = cache_dir(backbone, split)
    files = sorted(directory.glob("*.pt"))
    n = len(files)
    if n == 0:
        raise FileNotFoundError(f"No cache found in {directory}")
    sample = torch.load(files[0], map_location="cpu", weights_only=True)
    f1 = torch.empty((n, *sample["f1"].shape), dtype=torch.float16)
    f2 = torch.empty((n, *sample["f2"].shape), dtype=torch.float16)
    f3 = torch.empty((n, *sample["f3"].shape), dtype=torch.float16)
    y = torch.empty((n, *sample["y"].shape), dtype=torch.float32)
    counts = np.empty(n, dtype=np.float32)
    for i, path in enumerate(files):
        d = torch.load(path, map_location="cpu", weights_only=True)
        f1[i] = d["f1"]
        f2[i] = d["f2"]
        f3[i] = d["f3"]
        y[i] = d["y"]
        counts[i] = float(d["count"])
    if sigma is not None:
        # Recompute Gaussian target maps from raw GT mats so sigma can be ablated cleanly
        gt_dir = discover(Path("data/raw/ShanghaiTech")) / split / "ground_truth"
        out_stride = BACKBONE_SPECS[backbone]["out_stride"]
        h, w = y.shape[-2:]
        for i, path in enumerate(files):
            d = torch.load(path, map_location="cpu", weights_only=True)
            pts = loadmat(gt_dir / ("GT_" + d["stem"] + ".mat"))["image_info"][0, 0][0, 0][0]
            y[i] = torch.from_numpy(make_density_target(np.asarray(pts, np.float32), h, w, out_stride, sigma))
    return (f1, f2, f3), y, counts


@torch.inference_mode()
def recalibrate_bn(model: nn.Module, feats, ids: np.ndarray, batch_size: int = 32):
    """Recompute exact full-image BatchNorm2d running stats on training split only."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    saved_momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # exact cumulative moving average
    model.train()
    f1, f2, f3 = feats
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            ch = ids[start : start + batch_size]
            model((f1[ch].float(), f2[ch].float(), f3[ch].float()))
    for bn, mom in zip(bns, saved_momenta):
        bn.momentum = mom
    model.eval()


@torch.inference_mode()
def predict_counts(model: MultiScaleDensityHead, feats, ids: np.ndarray, batch_size: int = 8, tta_flip: bool = False):
    model.eval()
    f1, f2, f3 = feats
    preds = []
    for chunk in np.array_split(ids, max(1, (len(ids) + batch_size - 1) // batch_size)):
        b1, b2, b3 = f1[chunk].float(), f2[chunk].float(), f3[chunk].float()
        out = model((b1, b2, b3)).sum(dim=(1, 2, 3))
        if tta_flip:
            out_flip = model((b1.flip(-1), b2.flip(-1), b3.flip(-1))).sum(dim=(1, 2, 3))
            out = 0.5 * (out + out_flip)
        preds.append(out.numpy())
    return np.concatenate(preds)


def score_predictions(truth: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - truth
    abs_err = np.abs(err)
    res = {
        "n": int(len(truth)),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "by_count": {},
    }
    for lo, hi in [(0, 50), (50, 100), (100, 150), (150, 200), (200, float("inf"))]:
        mask = (truth >= lo) & (truth < hi)
        if mask.any():
            label = f"{int(lo)}-{'inf' if hi == float('inf') else int(hi)}"
            res["by_count"][label] = {
                "n": int(mask.sum()),
                "mae": float(abs_err[mask].mean()),
                "rmse": float(np.sqrt(np.mean(err[mask] ** 2))),
            }
    return res


def paired_bootstrap_ci(truth: np.ndarray, baseline_pred: np.ndarray, candidate_pred: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    delta = np.abs(baseline_pred - truth) - np.abs(candidate_pred - truth)
    means = rng.choice(delta, size=(n_boot, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def phase3_per_image_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Run or load cached exact Phase 3 baseline predictions on 316 test images."""
    cache_path = Path("runtime") / "phase3_test_preds.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return z["truth"], z["pred"]
    from ml.density import DensityEstimator

    est = DensityEstimator("models/density.pt", "models/spatial.pt", blend=False)
    truth, preds = [], []
    for _, rgb, pts in load_part_b_samples("test_data"):
        truth.append(float(len(pts)))
        preds.append(float(est.predict(rgb[:, :, ::-1])["count"]))
    truth_a, pred_a = np.array(truth, np.float32), np.array(preds, np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, truth=truth_a, pred=pred_a)
    return truth_a, pred_a


def train_one_head(
    backbone: str,
    feats,
    y: torch.Tensor,
    truth: np.ndarray,
    train_ids: np.ndarray,
    val_ids: np.ndarray | None,
    seed: int,
    config: dict,
    epochs: int = 160,
    patience: int = 30,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    ema_alpha: float = 0.05,
    eval_every: int = 5,
    verbose: bool = True,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f1, f2, f3 = feats
    h1, w1 = f1.shape[-2:]
    in_ch = BACKBONE_SPECS[backbone]["channels"]

    model = MultiScaleDensityHead(
        in_channels=in_ch,
        mid_ch=config.get("mid_ch", 64),
        use_fpn=config.get("use_fpn", True),
        use_aspp=config.get("use_aspp", True),
        use_perspective=config.get("use_perspective", True),
        dropout=config.get("dropout", 0.0),
        target_scale=config.get("target_scale", 0),
        out_scale=config.get("out_scale", 0),
    )
    # Initialize final bias conservatively for stable non-negative softplus density
    is_s16 = config.get("out_scale", 0) == 1 or (not config.get("use_fpn", True) and config.get("target_scale", 0) == 1)
    init_bias = -3.2 if is_s16 else -4.5
    nn.init.constant_(model.pred[-2].bias, init_bias)
    avg = copy.deepcopy(model).requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.01)

    count_weight = config.get("count_weight", 0.05)
    region_weight = config.get("region_weight", 0.05)
    full_img_prob = config.get("full_img_prob", 0.0)
    target_h, target_w = y.shape[-2:]
    scale_ratio_h = h1 / target_h
    patch_sizes = config.get("patch_sizes", [24, 32, 40])

    # Precompute full-image normalized vertical coordinate grid
    full_y = torch.linspace(0.0, 1.0, h1, dtype=torch.float32).view(1, 1, h1, 1).expand(1, 1, h1, w1)

    best_mae = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(avg.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_ids)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            if rng.random() < full_img_prob:
                b1, b2, b3 = f1[batch].float(), f2[batch].float(), f3[batch].float()
                by = y[batch]
                by_coord = full_y.expand(len(batch), -1, -1, -1)
            else:
                sz = int(rng.choice(patch_sizes))
                # Ensure divisible by 4 for exact stride-8/16/32 crop alignment
                sz_h = min(sz, h1) - (min(sz, h1) % 4)
                sz_w = min(sz, w1) - (min(sz, w1) % 4)
                # Single crop window per batch for clean vectorized tensor slicing
                r0 = int(rng.integers(0, h1 - sz_h + 1) // 4 * 4)
                c0 = int(rng.integers(0, w1 - sz_w + 1) // 4 * 4)
                b1 = f1[batch, :, r0 : r0 + sz_h, c0 : c0 + sz_w].float()
                b2 = f2[batch, :, r0 // 2 : (r0 + sz_h) // 2, c0 // 2 : (c0 + sz_w) // 2].float()
                b3 = f3[batch, :, r0 // 4 : (r0 + sz_h) // 4, c0 // 4 : (c0 + sz_w) // 4].float()
                yr0 = int(round(r0 / scale_ratio_h))
                yr1 = int(round((r0 + sz_h) / scale_ratio_h))
                yc0 = int(round(c0 / scale_ratio_h))
                yc1 = int(round((c0 + sz_w) / scale_ratio_h))
                by = y[batch, yr0:yr1, yc0:yc1]
                by_coord = full_y[:, :, r0 : r0 + sz_h, c0 : c0 + sz_w].expand(len(batch), -1, -1, -1)

            if rng.random() < 0.5:
                b1 = b1.flip(-1)
                b2 = b2.flip(-1)
                b3 = b3.flip(-1)
                by = by.flip(-1)

            pred = model((b1, b2, b3), y_coords=by_coord)
            if pred.shape[-2:] != by.shape[-2:]:
                # Mass-conserving area downsampling for density maps
                orig_area = float(by.shape[-2] * by.shape[-1])
                new_area = float(pred.shape[-2] * pred.shape[-1])
                by = nn.functional.interpolate(
                    by.unsqueeze(1), size=pred.shape[-2:], mode="area"
                ).squeeze(1) * (orig_area / new_area)
            loss = multiscale_density_loss(pred, by, count_weight=count_weight, region_weight=region_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(avg.parameters(), model.parameters()):
                    a.lerp_(b, ema_alpha)
                for a, b in zip(avg.buffers(), model.buffers()):
                    a.copy_(b)
        sched.step()

        if val_ids is not None and (epoch % eval_every == 0 or epoch == epochs):
            recalibrate_bn(avg, feats, train_ids)
            preds = predict_counts(avg, feats, val_ids)
            val_mae = float(np.abs(preds - truth[val_ids]).mean())
            if val_mae < best_mae:
                best_mae = val_mae
                best_epoch = epoch
                best_state = copy.deepcopy(avg.state_dict())
            if verbose and (epoch % 20 == 0 or epoch == best_epoch):
                print(f"  seed={seed} ep={epoch:3d} val_mae={val_mae:.3f} (best={best_mae:.3f}@{best_epoch})", flush=True)
            if epoch - best_epoch >= patience:
                break

    if val_ids is None:
        recalibrate_bn(avg, feats, train_ids)
        return avg.state_dict(), epochs, None
    return best_state, best_epoch, best_mae


def run_experiment(
    backbone: str,
    name: str,
    config: dict,
    seeds: list[int],
    epochs: int = 160,
    patience: int = 30,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    refit: bool = True,
    tta_flip: bool = True,
    sigma: float | None = None,
    threads: int = 8,
    cached_data: tuple | None = None,
):
    torch.set_num_threads(threads)
    print(f"\n=== Experiment: {name} | backbone={backbone} | seeds={seeds} ===", flush=True)
    if cached_data is not None:
        train_feats, train_y, train_truth, test_feats, test_truth, p3_truth, p3_pred = cached_data
    else:
        train_feats, train_y, train_truth = load_cached(backbone, "train_data", sigma=sigma)
        test_feats, _, test_truth = load_cached(backbone, "test_data")
        p3_truth, p3_pred = phase3_per_image_predictions()
    assert np.allclose(p3_truth, test_truth), "Test ground truth mismatch!"

    order = np.random.default_rng(42).permutation(400)
    val_ids = order[:80]
    tr_ids = order[80:]
    test_ids = np.arange(len(test_truth))
    in_ch = BACKBONE_SPECS[backbone]["channels"]

    val_runs = []
    refit_runs = []
    val_test_preds = []
    refit_test_preds = []
    val_states = []
    refit_states = []

    for seed in seeds:
        state_320, best_ep, best_val_mae = train_one_head(
            backbone, train_feats, train_y, train_truth, tr_ids, val_ids,
            seed=seed, config=config, epochs=epochs, patience=patience,
            batch_size=batch_size, lr=lr,
        )
        head = MultiScaleDensityHead(
            in_channels=in_ch,
            mid_ch=config.get("mid_ch", 64),
            use_fpn=config.get("use_fpn", True),
            use_aspp=config.get("use_aspp", True),
            use_perspective=config.get("use_perspective", True),
            dropout=0.0,
            target_scale=config.get("target_scale", 0),
            out_scale=config.get("out_scale", 0),
        )
        head.load_state_dict(state_320)
        p_test_320 = predict_counts(head, test_feats, test_ids, tta_flip=tta_flip)
        s_320 = score_predictions(test_truth, p_test_320)
        val_runs.append({
            "seed": seed,
            "best_epoch": best_ep,
            "validation_mae": best_val_mae,
            "test": s_320,
        })
        val_test_preds.append(p_test_320)
        val_states.append(state_320)
        print(
            f"  [320-trained] seed={seed} ep={best_ep} val={best_val_mae:.3f} "
            f"test_mae={s_320['mae']:.3f} rmse={s_320['rmse']:.3f} "
            f"dense200={s_320['by_count']['200-inf']['mae']:.3f}",
            flush=True,
        )

        if refit and best_ep > 0:
            state_400, _, _ = train_one_head(
                backbone, train_feats, train_y, train_truth, np.arange(400), None,
                seed=seed, config=config, epochs=best_ep, patience=patience,
                batch_size=batch_size, lr=lr, verbose=False,
            )
            head.load_state_dict(state_400)
            p_test_400 = predict_counts(head, test_feats, test_ids, tta_flip=tta_flip)
            s_400 = score_predictions(test_truth, p_test_400)
            refit_runs.append({
                "seed": seed,
                "epochs": best_ep,
                "validation_mae": best_val_mae,
                "test": s_400,
            })
            refit_test_preds.append(p_test_400)
            refit_states.append(state_400)
            print(
                f"  [400-refit]   seed={seed} ep={best_ep} "
                f"test_mae={s_400['mae']:.3f} rmse={s_400['rmse']:.3f} "
                f"dense200={s_400['by_count']['200-inf']['mae']:.3f}",
                flush=True,
            )

    ens_320 = np.mean(val_test_preds, axis=0)
    ens_320_score = score_predictions(test_truth, ens_320)
    seed_maes_320 = [r["test"]["mae"] for r in val_runs]
    result = {
        "name": name,
        "backbone": backbone,
        "config": config,
        "sigma": sigma,
        "tta_flip": tta_flip,
        "seeds": seeds,
        "lr": lr,
        "batch_size": batch_size,
        "train_320_runs": val_runs,
        "train_320_seed_mae_mean": float(np.mean(seed_maes_320)),
        "train_320_seed_mae_std": float(np.std(seed_maes_320, ddof=1)) if len(seed_maes_320) > 1 else 0.0,
        "train_320_ensemble": ens_320_score,
        "train_320_paired_ci_vs_phase3": paired_bootstrap_ci(test_truth, p3_pred, ens_320),
        "phase3_baseline": score_predictions(test_truth, p3_pred),
    }

    if refit_test_preds:
        ens_400 = np.mean(refit_test_preds, axis=0)
        ens_400_score = score_predictions(test_truth, ens_400)
        seed_maes_400 = [r["test"]["mae"] for r in refit_runs]
        result.update({
            "refit_400_runs": refit_runs,
            "refit_400_seed_mae_mean": float(np.mean(seed_maes_400)),
            "refit_400_seed_mae_std": float(np.std(seed_maes_400, ddof=1)) if len(seed_maes_400) > 1 else 0.0,
            "refit_400_ensemble": ens_400_score,
            "refit_400_paired_ci_vs_phase3": paired_bootstrap_ci(test_truth, p3_pred, ens_400),
        })
        print(
            f"  >> ENSEMBLE 400-refit: MAE={ens_400_score['mae']:.3f} RMSE={ens_400_score['rmse']:.3f} "
            f"Dense200={ens_400_score['by_count']['200-inf']['mae']:.3f} "
            f"CI_vs_P3={[round(v, 3) for v in result['refit_400_paired_ci_vs_phase3']]}",
            flush=True,
        )

    out_dir = Path("runtime") / "phase4_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"{name}_preds.npz",
        truth=test_truth,
        ens_320=ens_320,
        ens_400=np.mean(refit_test_preds, axis=0) if refit_test_preds else ens_320,
    )
    torch.save(
        {
            "backbone": backbone,
            "config": config,
            "tta_flip": tta_flip,
            "seeds": seeds,
            "heads_320": val_states,
            "heads_400": refit_states,
            "metrics": result,
        },
        out_dir / f"{name}.pt",
    )
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["cache", "train", "ablate"])
    p.add_argument("--backbone", default="convnext_tiny", choices=list(BACKBONE_SPECS))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--sigma", type=float, default=1.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--name", default="p4_full")
    p.add_argument("--no-refit", action="store_true")
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.action == "cache":
        cache_features(args.backbone, "train_data", threads=args.threads, sigma=args.sigma, force=args.force)
        cache_features(args.backbone, "test_data", threads=args.threads, sigma=args.sigma, force=args.force)
    elif args.action == "train":
        config = dict(
            mid_ch=96, use_fpn=True, use_aspp=True, use_perspective=True,
            dropout=0.1, count_weight=0.05, region_weight=0.05, full_img_prob=0.25,
            patch_sizes=[32, 48, 64],
        )
        run_experiment(
            args.backbone, args.name, config, args.seeds,
            epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
            lr=args.lr, refit=not args.no_refit, tta_flip=not args.no_tta, threads=args.threads,
        )
    elif args.action == "ablate":
        torch.set_num_threads(args.threads)
        train_feats, train_y, train_truth = load_cached(args.backbone, "train_data")
        test_feats, _, test_truth = load_cached(args.backbone, "test_data")
        p3_truth, p3_pred = phase3_per_image_predictions()
        cached_data = (train_feats, train_y, train_truth, test_feats, test_truth, p3_truth, p3_pred)
        ablations = [
            (f"{args.backbone}_s16_only", dict(mid_ch=48, use_fpn=False, use_aspp=False, use_perspective=False, target_scale=1, out_scale=1, count_weight=0.05, region_weight=0.0, patch_sizes=[24, 32, 40])),
            (f"{args.backbone}_fpn_s16", dict(mid_ch=48, use_fpn=True, use_aspp=False, use_perspective=False, out_scale=1, count_weight=0.05, region_weight=0.0, patch_sizes=[24, 32, 40])),
            (f"{args.backbone}_fpn_aspp_s16", dict(mid_ch=48, use_fpn=True, use_aspp=True, use_perspective=False, out_scale=1, count_weight=0.05, region_weight=0.0, patch_sizes=[24, 32, 40])),
            (f"{args.backbone}_fpn_aspp_persp_s16", dict(mid_ch=48, use_fpn=True, use_aspp=True, use_perspective=True, out_scale=1, count_weight=0.05, region_weight=0.0, patch_sizes=[24, 32, 40])),
            (f"{args.backbone}_full_msloss_s16", dict(mid_ch=48, use_fpn=True, use_aspp=True, use_perspective=True, out_scale=1, count_weight=0.05, region_weight=0.05, patch_sizes=[24, 32, 40])),
        ]
        summary = []
        for nm, cfg in ablations:
            res = run_experiment(
                args.backbone, nm, cfg, args.seeds,
                epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                lr=args.lr, refit=not args.no_refit, tta_flip=not args.no_tta, threads=args.threads,
                cached_data=cached_data,
            )
            summary.append(res)
        Path("reports").mkdir(exist_ok=True)
        Path(f"reports/phase4_ablation_{args.backbone}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

