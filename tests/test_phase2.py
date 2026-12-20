import json

import numpy as np
import pytest
import torch

from ml.features import zone_inputs
from ml.forecast import FEATURE_NAMES, CountForecaster, make_lstm
from ml.pose import compute_kinematic_score
from training.ablation import evaluate
from training.evaluate_density_v2 import scores
from training.train_density_v2 import crop_sample
from training.train_forecast_v2 import partition_sequences, windows


def test_half_frame_density_and_pose():
    estimate = {"map": np.ones((4, 4))}
    poses = [
        dict(track_id=1, kinematic_score=0.4),
        dict(track_id=2, kinematic_score=0.8),
    ]
    left = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]
    right = [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]
    d, k, f = zone_inputs([{"track_id": 1}], {}, poses, estimate, left)
    assert (d, k, f) == (8, 0.4, [1, 0, 2, 2, 0.4])
    d, k, f = zone_inputs([], {}, poses, estimate, right)
    assert d == 8 and k is None


def test_legacy_lstm():
    model = CountForecaster("models/forecast.pt")
    for i in range(15):
        model.update(i / 2, 10)
    assert np.isfinite(model.predict()["count"])


def test_delta_is_per_second(tmp_path):
    model = make_lstm(5)
    file = tmp_path / "model.pt"
    torch.save(
        dict(
            state_dict=model.state_dict(),
            metadata=dict(
                input_size=5,
                window=8,
                horizon=3,
                source="fixture",
                feature_mean=[0] * 5,
                feature_std=[1] * 5,
            ),
        ),
        file,
    )
    forecaster = CountForecaster(file)
    for i in range(15):
        forecaster.update(i / 2, i, [i, 0, 1, 1, 0])
    sequence = []
    forecaster.model.register_forward_pre_hook(lambda m, x: sequence.append(x[0]))
    assert forecaster.predict()["count"] is not None
    assert sequence[0][0, :, 1].tolist() == [0] + [2] * 7


def test_split_and_labels():
    rows = [
        dict.fromkeys(FEATURE_NAMES, 0)
        | dict(recording=i, sequence="same", timestamp=j, target_count=j + 1)
        for i in range(7)
        for j in range(15)
    ]
    parts = partition_sequences(rows)
    assert [len({r["recording"] for r in p}) for p in parts] == [5, 1, 1]
    x, y = windows(parts[0], 8, 3, FEATURE_NAMES)
    assert x.shape == (25, 8, 5) and y[0] == 11


def test_transforms_conserve_heads():
    for seed in range(5):
        _, grid, count = crop_sample(
            np.zeros((320, 320, 3), np.uint8),
            np.array([[150.0, 150.0], [180.0, 180.0]]),
            np.random.default_rng(seed),
        )
        assert count == 2 and grid.sum().item() == pytest.approx(2)


def test_stalling_and_direction():
    assert compute_kinematic_score([(0, 0)] * 10) == pytest.approx(0.6)
    assert compute_kinematic_score([(i * 0.02, 0) for i in range(10)]) == 0


def test_metric_bins():
    m = scores([0, 49, 50], [1, 50, 51])
    assert m["mae"] == 1 and m["by_count"]["0-50"]["n"] == 2
    assert m["by_count"]["200-inf"] is None


def test_review_cannot_change_live_alerts(tmp_path, monkeypatch):
    z = dict(
        id="x",
        count=10,
        capacity=10,
        density_count=10,
        pose_score=0.2,
        motion={},
        forecast=dict(count=15, method="count_lstm"),
        risk=dict(tier="High"),
    )
    path = tmp_path / "clip.json"
    path.write_text(
        json.dumps([dict(zones=[z], timestamp=i, scene_cut=False) for i in range(4)])
    )
    monkeypatch.setattr("training.ablation.review", lambda *args: ("reject", 100, 5))
    result = evaluate(
        [dict(history=str(path), zone="x", incident=True, frames=["frame"])], "fixture"
    )
    assert result["metrics"]["full"]["tp"] == 1
    assert result["metrics"]["vlm_review"]["fn"] == 1


def test_crowdhuman_clipping():
    from training.prepare_crowdhuman import box

    record = dict(tag="person", fbox=[-10, 0, 20, 20])
    assert box(record, 100, 100) == "0 0.05 0.1 0.1 0.2"
    assert box(record | dict(extra={"ignore": 1}), 100, 100) is None


def test_blend_preserves_count_and_checks_backbone(tmp_path):
    import hashlib

    from ml.density import DensityEstimator, DensityNet
    from ml.native import compact_head

    base = tmp_path / "base.pt"
    heads = tmp_path / "heads.pt"
    torch.save({"state_dict": DensityNet().state_dict()}, base)
    bundle = {
        "heads": [compact_head().state_dict()],
        "sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
    }
    torch.save(bundle, heads)
    image = np.zeros((97, 135, 3), dtype=np.uint8)
    legacy = DensityEstimator(base).predict(image)
    native = DensityEstimator(base, heads).predict(image)
    blend = DensityEstimator(base, heads, blend=True).predict(image)
    assert blend["map"].sum() == pytest.approx((native["count"] + legacy["count"]) / 2)
    torch.save(bundle | {"sha256": "mismatch"}, heads)
    with pytest.raises(ValueError):
        DensityEstimator(base, heads)
