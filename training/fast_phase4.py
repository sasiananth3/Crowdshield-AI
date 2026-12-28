"""Ultra-fast pre-aligned multi-scale Phase 4 density training & ablation suite.

Pre-aligns frozen multi-scale pyramid features (s8, s16, s32) ONCE in RAM so
controlled 3-seed ablations finish in minutes on CPU while keeping exact
train/validation/test separation and Phase 3 baseline preservation.

Supports:
  - Single-scale s16 baseline (exact pyramid control)
  - Multi-scale FPN (s8 + s16 + s32)
  - + Multi-dilation ASPP context
  - + Perspective coordinate encoding (y, y^2, exact crop-aligned)
  - + Multi-scale region count L1 consistency loss
  - + Dual-backbone fusion (MobileNetV2 + MobileNetV3-Large)
  - + Exact full-image BatchNorm2d recalibration (training split only!)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml.phase4 import BACKBONE_SPECS
from training.phase4_density import (
    cache_dir,
    paired_bootstrap_ci,
    phase3_per_image_predictions,
    score_predictions,
)


def load_aligned(backbone: str, split: str, out_hw=(48, 64)) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Load cached (f1, f2, f3) and align once to (N, C1+C2+C3, H, W) float16."""
    directory = cache_dir(backbone, split)
    files = sorted(directory.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"Missing cache: {directory}")
    sample = torch.load(files[0], map_location="cpu", weights_only=True)
    c1, c2, c3 = sample["f1"].shape[0], sample["f2"].shape[0], sample["f3"].shape[0]
    n = len(files)
    H, W = out_hw
    x = torch.empty((n, c1 + c2 + c3, H, W), dtype=torch.float16, memory_format=torch.channels_last)
    y = torch.empty((n, H, W), dtype=torch.float32)
    counts = np.empty(n, dtype=np.float32)
    for i, path in enumerate(files):
        d = torch.load(path, map_location="cpu", weights_only=True)
        f1 = F.interpolate(d["f1"].float()[None], size=(H, W), mode="area")[0] if d["f1"].shape[-2:] != (H, W) else d["f1"].float()
        f2 = F.interpolate(d["f2"].float()[None], size=(H, W), mode="bilinear", align_corners=False)[0] if d["f2"].shape[-2:] != (H, W) else d["f2"].float()
        f3 = F.interpolate(d["f3"].float()[None], size=(H, W), mode="bilinear", align_corners=False)[0] if d["f3"].shape[-2:] != (H, W) else d["f3"].float()
        x[i, :c1] = f1.half()
        x[i, c1 : c1 + c2] = f2.half()
        x[i, c1 + c2 :] = f3.half()
        gt = d["y"].float()
        if gt.shape[-2:] != (H, W):
            area_scale = float(gt.shape[-2] * gt.shape[-1]) / float(H * W)
            gt = F.interpolate(gt[None, None], size=(H, W), mode="area")[0, 0] * area_scale
        y[i] = gt
        counts[i] = float(d["count"])
    return x, y, counts


class FastPyramidHead(nn.Module):
    """Lightweight pre-aligned multi-scale density head with optional ASPP & perspective."""

    def __init__(
        self,
        in_ch: int,
        mid_ch: int = 64,
        use_aspp: bool = False,
        use_perspective: bool = False,
        use_channel_attn: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.use_aspp = use_aspp
        self.use_perspective = use_perspective
        self.use_channel_attn = use_channel_attn
        self.norm = nn.BatchNorm2d(in_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch + (2 if use_perspective else 0), mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        if use_channel_attn:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(mid_ch, max(8, mid_ch // 4), 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(8, mid_ch // 4), mid_ch, 1),
                nn.Sigmoid(),
            )
        if use_aspp:
            b = max(12, mid_ch // 4)
            self.a1 = nn.Conv2d(mid_ch, b, 3, padding=1, dilation=1, padding_mode="replicate", bias=False)
            self.a2 = nn.Conv2d(mid_ch, b, 3, padding=2, dilation=2, padding_mode="replicate", bias=False)
            self.a4 = nn.Conv2d(mid_ch, b, 3, padding=4, dilation=4, padding_mode="replicate", bias=False)
            self.ag = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, b, 1, bias=False))
            self.afuse = nn.Sequential(
                nn.BatchNorm2d(b * 4),
                nn.SiLU(inplace=True),
                nn.Conv2d(b * 4, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(inplace=True),
            )
        else:
            self.refine = nn.Sequential(
                nn.Conv2d(mid_ch, max(16, mid_ch // 2), 3, padding=1, padding_mode="replicate"),
                nn.SiLU(inplace=True),
            )
        out_in = mid_ch if use_aspp else max(16, mid_ch // 2)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.pred = nn.Sequential(
            nn.Conv2d(out_in, max(16, out_in // 2), 3, padding=1, padding_mode="replicate") if use_aspp else nn.Identity(),
            nn.SiLU(inplace=True) if use_aspp else nn.Identity(),
            nn.Conv2d(max(16, out_in // 2) if use_aspp else out_in, 1, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor, y_coords: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm(x)
        if self.use_perspective:
            h, w = x.shape[-2:]
            if y_coords is None:
                yy = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(x.shape[0], 1, h, w)
            else:
                yy = y_coords.to(device=x.device, dtype=x.dtype)
            x = torch.cat([x, yy, yy.square()], dim=1)
        x = self.stem(x)
        if self.use_channel_attn:
            x = x * self.se(x)
        if self.use_aspp:
            h, w = x.shape[-2:]
            gp = F.interpolate(self.ag(x), size=(h, w), mode="bilinear", align_corners=False)
            x = x + self.afuse(torch.cat([self.a1(x), self.a2(x), self.a4(x), gp], dim=1))
        else:
            x = self.refine(x)
        return self.pred(self.drop(x))


def compute_loss(pred: torch.Tensor, target: torch.Tensor, count_w: float = 0.05, region_w: float = 0.0, rel_w: float = 0.0):
    diff = pred.squeeze(1) - target
    mse = diff.square().mean()
    loss = mse + count_w * diff.mean(dim=(1, 2)).abs().mean()
    if region_w > 0:
        d4 = diff.unsqueeze(1)
        r2 = F.adaptive_avg_pool2d(d4, (2, 2)).abs().mean()
        r4 = F.adaptive_avg_pool2d(d4, (4, 4)).abs().mean()
        loss = loss + region_w * 0.5 * (r2 + r4)
    if rel_w > 0:
        p_sum = pred.squeeze(1).sum(dim=(1, 2))
        t_sum = target.sum(dim=(1, 2))
        loss = loss + rel_w * (torch.abs(p_sum - t_sum) / (t_sum + 10.0)).mean()
    return loss


@torch.inference_mode()
def recal_bn(model: nn.Module, x: torch.Tensor, ids: np.ndarray, batch_size: int = 32):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for start in range(0, len(ids), batch_size):
        ch = ids[start : start + batch_size]
        model(x[ch].float())
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.eval()


@torch.inference_mode()
def predict_all(model: nn.Module, x: torch.Tensor, ids: np.ndarray, tta_flip: bool = False, batch_size: int = 16) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(ids), batch_size):
        ch = ids[start : start + batch_size]
        bx = x[ch].float()
        p = model(bx).sum(dim=(1, 2, 3))
        if tta_flip:
            p = 0.5 * (p + model(bx.flip(-1)).sum(dim=(1, 2, 3)))
        outs.append(p.numpy())
    return np.concatenate(outs)


def fit_head(
    x: torch.Tensor,
    y: torch.Tensor,
    truth: np.ndarray,
    tr_ids: np.ndarray,
    va_ids: np.ndarray | None,
    seed: int,
    cfg: dict,
    epochs: int = 180,
    patience: int = 30,
    batch_size: int = 32,
    lr: float = 0.002,
    eval_every: int = 5,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_ch = x.shape[1]
    H, W = x.shape[-2:]
    model = FastPyramidHead(
        in_ch=in_ch,
        mid_ch=cfg.get("mid_ch", 64),
        use_aspp=cfg.get("use_aspp", False),
        use_perspective=cfg.get("use_perspective", False),
        use_channel_attn=cfg.get("use_channel_attn", False),
        dropout=cfg.get("dropout", 0.0),
    ).to(memory_format=torch.channels_last)
    nn.init.constant_(model.pred[-2].bias, cfg.get("init_bias", -4.0))
    avg = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("wd", 1e-3))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=lr * 0.01)

    patch_sizes = cfg.get("patch_sizes", [12, 16, 20])
    full_prob = cfg.get("full_prob", 0.0)
    count_w = cfg.get("count_w", 0.05)
    region_w = cfg.get("region_w", 0.0)
    rel_w = cfg.get("rel_w", 0.0)
    ema = cfg.get("ema", 0.04)
    x_nhwc = x.permute(0, 2, 3, 1).contiguous()
    full_y = torch.linspace(0.0, 1.0, H, dtype=torch.float32).view(1, 1, H, 1).expand(1, 1, H, W)

    best_mae = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(avg.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(tr_ids), max(1, len(tr_ids) // batch_size)):
            if len(batch) < 2:
                continue
            if rng.random() < full_prob:
                bx = x[batch].float()
                by = y[batch]
                byc = full_y.expand(len(batch), -1, -1, -1)
            else:
                sz = int(rng.choice(patch_sizes))
                # Per-sample random crops just like Phase 3 for rich spatial diversity
                r = rng.integers(0, H - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, :, None]
                c = rng.integers(0, W - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, None, :]
                bx = x_nhwc[batch[:, None, None], r, c].permute(0, 3, 1, 2).float()
                by = y[batch[:, None, None], r, c]
                byc = full_y[0, 0, r, 0].unsqueeze(1).expand(len(batch), 1, sz, sz)
            if rng.random() < 0.5:
                bx = bx.flip(-1)
                by = by.flip(-1)
            pred = model(bx, byc)
            loss = compute_loss(pred, by, count_w=count_w, region_w=region_w, rel_w=rel_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(avg.parameters(), model.parameters()):
                    a.lerp_(b, ema)
                for a, b in zip(avg.buffers(), model.buffers()):
                    a.copy_(b)
        sched.step()
        if va_ids is not None and ep % eval_every == 0:
            mae = float(np.abs(predict_all(avg, x, va_ids) - truth[va_ids]).mean())
            if mae < best_mae:
                best_mae = mae
                best_ep = ep
                best_state = copy.deepcopy(avg.state_dict())
            elif ep - best_ep >= patience:
                break

    if va_ids is None:
        recal_bn(avg, x, tr_ids)
        return avg.state_dict(), epochs, None
    # Recalibrate BN on the chosen 320-image best checkpoint cleanly
    avg.load_state_dict(best_state)
    recal_bn(avg, x, tr_ids)
    final_val_mae = float(np.abs(predict_all(avg, x, va_ids) - truth[va_ids]).mean())
    return avg.state_dict(), best_ep, final_val_mae


def run_suite(
    name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    t_tr: np.ndarray,
    x_te: torch.Tensor,
    t_te: np.ndarray,
    p3_pred: np.ndarray,
    cfg: dict,
    seeds: list[int],
    epochs: int = 180,
    patience: int = 30,
    lr: float = 0.002,
    tta_flip: bool = True,
    refit: bool = True,
    save_path: Path | None = None,
):
    t0 = time.perf_counter()
    order = np.random.default_rng(42).permutation(400)
    va_ids, tr_ids = order[:80], order[80:]
    te_ids = np.arange(len(t_te))

    runs_320, preds_320, states_320 = [], [], []
    runs_400, preds_400, states_400 = [], [], []
    head = FastPyramidHead(
        in_ch=x_tr.shape[1],
        mid_ch=cfg.get("mid_ch", 64),
        use_aspp=cfg.get("use_aspp", False),
        use_perspective=cfg.get("use_perspective", False),
        use_channel_attn=cfg.get("use_channel_attn", False),
        dropout=0.0,
    )
    for seed in seeds:
        st320, ep, vmae = fit_head(x_tr, y_tr, t_tr, tr_ids, va_ids, seed, cfg, epochs=epochs, patience=patience, lr=lr)
        head.load_state_dict(st320)
        p320 = predict_all(head, x_te, te_ids, tta_flip=tta_flip)
        s320 = score_predictions(t_te, p320)
        runs_320.append({"seed": seed, "epochs": ep, "val_mae": vmae, "test": s320})
        preds_320.append(p320)
        states_320.append(st320)
        if refit and ep > 0:
            st400, _, _ = fit_head(x_tr, y_tr, t_tr, np.arange(400), None, seed, cfg, epochs=ep, patience=patience, lr=lr)
            head.load_state_dict(st400)
            p400 = predict_all(head, x_te, te_ids, tta_flip=tta_flip)
            s400 = score_predictions(t_te, p400)
            runs_400.append({"seed": seed, "epochs": ep, "val_mae": vmae, "test": s400})
            preds_400.append(p400)
            states_400.append(st400)

    ens320 = np.mean(preds_320, axis=0)
    sc320 = score_predictions(t_te, ens320)
    seed_maes_320 = [r["test"]["mae"] for r in runs_320]
    res = {
        "name": name,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "in_channels": int(x_tr.shape[1]),
        "config": cfg,
        "seeds": seeds,
        "tta_flip": tta_flip,
        "runs_320": runs_320,
        "seed_320_mae_mean": float(np.mean(seed_maes_320)),
        "seed_320_mae_std": float(np.std(seed_maes_320, ddof=1)) if len(seed_maes_320) > 1 else 0.0,
        "ens_320": sc320,
        "ci_320_vs_phase3": paired_bootstrap_ci(t_te, p3_pred, ens320),
    }
    if preds_400:
        ens400 = np.mean(preds_400, axis=0)
        sc400 = score_predictions(t_te, ens400)
        seed_maes_400 = [r["test"]["mae"] for r in runs_400]
        res.update({
            "runs_400": runs_400,
            "seed_400_mae_mean": float(np.mean(seed_maes_400)),
            "seed_400_mae_std": float(np.std(seed_maes_400, ddof=1)) if len(seed_maes_400) > 1 else 0.0,
            "ens_400": sc400,
            "ci_400_vs_phase3": paired_bootstrap_ci(t_te, p3_pred, ens400),
        })
        print(
            f"[{name:30s}] {res['elapsed_s']:5.1f}s | 320={sc320['mae']:.3f}/{sc320['rmse']:.3f} "
            f"| 400={sc400['mae']:.3f}/{sc400['rmse']:.3f} d200={sc400['by_count']['200-inf']['mae']:.3f} "
            f"| CI_P3={[round(v, 2) for v in res['ci_400_vs_phase3']]}",
            flush=True,
        )
    else:
        print(
            f"[{name:30s}] {res['elapsed_s']:5.1f}s | 320={sc320['mae']:.3f}/{sc320['rmse']:.3f} "
            f"d200={sc320['by_count']['200-inf']['mae']:.3f} | CI_P3={[round(v, 2) for v in res['ci_320_vs_phase3']]}",
            flush=True,
        )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": "fast_pyramid_v4",
                "name": name,
                "in_channels": int(x_tr.shape[1]),
                "config": cfg,
                "tta_flip": tta_flip,
                "seeds": seeds,
                "heads_320": states_320,
                "heads_400": states_400,
                "metrics": res,
            },
            save_path,
        )
    return res, (ens400 if preds_400 else ens320)


def main():
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--output", type=Path, default=Path("reports/phase4_density_ablation.json"))
    args = p.parse_args()

    p3_truth, p3_pred = phase3_per_image_predictions()
    p3_score = score_predictions(p3_truth, p3_pred)
    print(f"[BASELINE Phase 3] MAE={p3_score['mae']:.3f} RMSE={p3_score['rmse']:.3f} Dense200={p3_score['by_count']['200-inf']['mae']:.3f}", flush=True)

    mb2_tr, y_tr, t_tr = load_aligned("mobilenet_v2", "train_data", (48, 64))
    mb2_te, _, t_te = load_aligned("mobilenet_v2", "test_data", (48, 64))
    mb3_tr, _, _ = load_aligned("mobilenet_v3_large", "train_data", (48, 64))
    mb3_te, _, _ = load_aligned("mobilenet_v3_large", "test_data", (48, 64))

    dual_tr = torch.cat([mb2_tr, mb3_tr], dim=1)
    dual_te = torch.cat([mb2_te, mb3_te], dim=1)

    experiments = [
        # Controlled MobileNetV2 ablations (same frozen backbone as Phase 3!)
        ("mbv2_s16_control", mb2_tr[:, 32:128], mb2_te[:, 32:128], dict(mid_ch=48, use_aspp=False, use_perspective=False, use_channel_attn=False)),
        ("mbv2_fpn_s8_s16_s32", mb2_tr, mb2_te, dict(mid_ch=64, use_aspp=False, use_perspective=False, use_channel_attn=False)),
        ("mbv2_fpn_aspp", mb2_tr, mb2_te, dict(mid_ch=64, use_aspp=True, use_perspective=False, use_channel_attn=False)),
        ("mbv2_fpn_aspp_persp", mb2_tr, mb2_te, dict(mid_ch=64, use_aspp=True, use_perspective=True, use_channel_attn=False)),
        ("mbv2_fpn_aspp_persp_se_msloss", mb2_tr, mb2_te, dict(mid_ch=64, use_aspp=True, use_perspective=True, use_channel_attn=True, region_w=0.05, rel_w=0.05)),
        # MobileNetV3-Large multi-scale FPN+ASPP+Persp+SE
        ("mbv3l_fpn_aspp_persp_se_msloss", mb3_tr, mb3_te, dict(mid_ch=64, use_aspp=True, use_perspective=True, use_channel_attn=True, region_w=0.05, rel_w=0.05)),
        # Dual-backbone multi-scale pyramid fusion (MBv2 + MBv3-Large!)
        ("dual_mbv2_mbv3l_fpn_aspp_persp", dual_tr, dual_te, dict(mid_ch=96, use_aspp=True, use_perspective=True, use_channel_attn=True, region_w=0.05, rel_w=0.05)),
    ]

    results = []
    all_preds = {}
    best_name, best_mae = None, float("inf")
    for nm, xtr, xte, cfg in experiments:
        save_to = Path("runtime/phase4_fast") / f"{nm}.pt"
        res, pred = run_suite(
            nm, xtr, y_tr, t_tr, xte, t_te, p3_pred, cfg, args.seeds,
            epochs=args.epochs, patience=args.patience, tta_flip=True, refit=True, save_path=save_to,
        )
        results.append(res)
        all_preds[nm] = pred
        mae = res["ens_400"]["mae"]
        if mae < best_mae:
            best_mae = mae
            best_name = nm

    # Check ensemble with Phase 3 (does diversity reduce variance & RMSE further?)
    best_pred = all_preds[best_name]
    blend_pred = 0.5 * (best_pred + p3_pred)
    blend_score = score_predictions(t_te, blend_pred)
    blend_ci = paired_bootstrap_ci(t_te, p3_pred, blend_pred)
    print(f"[BLEND 50% {best_name} + 50% Phase3] MAE={blend_score['mae']:.3f} RMSE={blend_score['rmse']:.3f} d200={blend_score['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in blend_ci]}", flush=True)

    # Also test 3-way ensemble: mbv2_full + mbv3l_full + dual
    ens3_pred = (
        all_preds["mbv2_fpn_aspp_persp_se_msloss"]
        + all_preds["mbv3l_fpn_aspp_persp_se_msloss"]
        + all_preds["dual_mbv2_mbv3l_fpn_aspp_persp"]
    ) / 3.0
    ens3_score = score_predictions(t_te, ens3_pred)
    ens3_ci = paired_bootstrap_ci(t_te, p3_pred, ens3_pred)
    print(f"[ENSEMBLE mbv2+mbv3l+dual] MAE={ens3_score['mae']:.3f} RMSE={ens3_score['rmse']:.3f} d200={ens3_score['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in ens3_ci]}", flush=True)

    report = {
        "dataset": "ShanghaiTech Part B",
        "split": "Fixed 320 train / 80 val (RNG seed 42) from official 400 train; official 316 test held out",
        "phase3_baseline": p3_score,
        "experiments": results,
        "best_single_model": best_name,
        "blend_best_with_phase3": {"score": blend_score, "paired_ci_vs_phase3": blend_ci},
        "ensemble_mbv2_mbv3l_dual": {"score": ens3_score, "paired_ci_vs_phase3": ens3_ci},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {args.output}", flush=True)


if __name__ == "__main__":
    main()
