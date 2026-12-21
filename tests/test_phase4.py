"""Tests for Phase 4 multi-scale density, residual LSTM, adaptive risk, and metrics."""

import json

import numpy as np
import pytest
import torch

from ml.forecast import CountForecaster, make_lstm
from ml.phase4 import MultiScaleDensityHead, multiscale_density_loss
from ml.risk import assess, load_adaptive_weights
from training.evaluate_risk import (
    classification_metrics,
    compute_pr_auc,
    fit_adaptive_weights,
)


def test_multiscale_density_head_shapes_and_nonnegative():
    f1 = torch.randn(2, 40, 48, 64)
    f2 = torch.randn(2, 112, 24, 32)
    f3 = torch.randn(2, 960, 12, 16)
    for cfg in (
        dict(use_fpn=False, use_aspp=False, use_perspective=False, target_scale=1),
        dict(use_fpn=True, use_aspp=False, use_perspective=False),
        dict(use_fpn=True, use_aspp=True, use_perspective=False),
        dict(use_fpn=True, use_aspp=True, use_perspective=True),
    ):
        head = MultiScaleDensityHead((40, 112, 960), mid_ch=48, **cfg)
        out = head((f1, f2, f3))
        expected_hw = (24, 32) if not cfg["use_fpn"] else (48, 64)
        assert out.shape == (2, 1, *expected_hw)
        assert (out >= 0).all()
        target = torch.rand(2, *expected_hw) * 0.1
        loss = multiscale_density_loss(out, target, count_weight=0.05, region_weight=0.05)
        assert torch.isfinite(loss)
        assert loss.item() >= 0


def test_residual_multivariate_lstm_roundtrip(tmp_path):
    model = make_lstm(input_size=5, hidden_size=32, num_layers=2, dropout=0.1)
    ckpt = tmp_path / "forecast_v3.pt"
    meta = {
        "window": 6,
        "horizon": 10,
        "input_size": 5,
        "hidden_size": 32,
        "num_layers": 2,
        "dropout": 0.1,
        "residual": True,
        "recompute_delta": True,
        "feature_mean": [10.0, 0.0, 2.5, 4.0, 0.2],
        "feature_std": [5.0, 2.0, 1.0, 1.5, 0.1],
        "target_mean": 0.0,
        "target_std": 3.0,
    }
    torch.save({"state_dict": model.state_dict(), "metadata": meta}, ckpt)
    fc = CountForecaster(ckpt)
    for t in range(8):
        fc.update(float(t), 10.0 + t, [10.0 + t, 1.0, 2.5, 4.0, 0.2])
    out = fc.predict(horizon=10)
    assert out["method"] == "count_lstm"
    assert out["horizon_seconds"] == 10
    assert out["residual"] is True
    assert out["count"] is not None and out["count"] >= 0.0


def test_adaptive_weights_load_and_assess(tmp_path):
    cfg = tmp_path / "weights.json"
    cfg.write_text(json.dumps({"weights": {"density": 2, "occupancy": 1, "movement": 1, "forecast": 0}, "validated": False}))
    w = load_adaptive_weights(cfg)
    assert w["density"] == pytest.approx(0.5)
    assert sum(w[k] for k in ("density", "occupancy", "movement", "forecast")) == pytest.approx(1.0)
    r = assess(10, 10, {}, {"count": 10}, density_count=10, weights=w)
    assert r["method"] == "adaptive_fusion_v4"
    assert r["score"] == pytest.approx(75.0)
    # Default path stays exact Phase 3 fusion_v3
    r_def = assess(10, 10, {}, {"count": 10}, density_count=10)
    assert r_def["method"] == "fusion_v3"
    assert r_def["score"] == pytest.approx(60.0)


def test_risk_metrics_and_weight_fitting():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_scores = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3])
    y_pred = y_scores >= 0.5
    assert compute_pr_auc(y_true, y_scores) == pytest.approx(1.0)
    m = classification_metrics(y_true, y_pred, y_scores, total_hours=2.0, false_alert_count=1, lead_times=[12.0, 15.0])
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["missed_incident_rate"] == pytest.approx(0.0)
    assert m["false_alerts_per_hour"] == pytest.approx(0.5)
    assert m["lead_time"]["median_s"] == pytest.approx(13.5)

    rng = np.random.default_rng(0)
    X = np.vstack([rng.uniform(0.6, 1.0, (20, 4)), rng.uniform(0.0, 0.3, (20, 4))])
    y = np.array([1] * 20 + [0] * 20)
    fitted = fit_adaptive_weights(X, y)
    assert sum(fitted["weights"].values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in fitted["weights"].values())


def test_phase4_pyramid_win_head():
    from ml.phase4_win import Phase4PyramidHead

    x = torch.randn(2, 448, 24, 32)
    for use_dil in (False, True):
        for use_persp in (False, True):
            head = Phase4PyramidHead(448, mid_ch=48, use_dilated=use_dil, use_perspective=use_persp)
            out = head(x)
            assert out.shape == (2, 1, 24, 32)
            assert (out >= 0).all()


