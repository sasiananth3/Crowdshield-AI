import hashlib

import numpy as np
import pytest
import torch

from ml.density import DensityEstimator, DensityNet
from ml.phase3 import density_head
from training import phase4 as p
from training.phase3_cached import train
from training.profile_phase4 import profile


def test_partition():
    train_ids, val = p.partition()
    assert len(train_ids) == 320 and len(val) == 80
    assert sorted(np.r_[train_ids, val]) == list(range(400))
    np.testing.assert_array_equal(p.partition()[1], val)


def test_region_error_survives_cancellation():
    local = torch.ones(2, 8, 8)
    local[:, :4] *= -1
    mixed = torch.ones_like(local)
    mixed[:, ::2] *= -1
    assert local.mean() == mixed.mean() == 0
    assert p.region_loss(local) > p.region_loss(mixed)
    assert p.region_loss(torch.zeros_like(local)) == 0


def test_small_refit():
    x = torch.randn(32, 48, 64, 96).half()
    y = torch.zeros(32, 48, 64)
    model, _, _ = train(
        (x, y, np.zeros(32)),
        np.arange(32),
        None,
        42,
        1,
        loss_fn=p.region_loss,
        sizes=(32,),
    )
    assert all(torch.isfinite(param).all() for param in model.parameters())


def test_pairs_and_bins():
    result = p.comparison([0, 199, 200], [2, 201, 202], [1, 200, 201])
    assert result["paired_mae_reduction_95pct"] == [1, 1]
    assert result["phase4"]["by_count"]["200-inf"]["n"] == 1
    assert result["phase4"]["rmse"] == 1
    for bad in ([1], [float("nan"), 0, 0]):
        with pytest.raises(ValueError):
            p.comparison([0, 1, 2], [0, 1, 2], bad)


def test_bundle_and_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p.BASE.parent.mkdir()
    (tmp_path / "runtime").mkdir()
    torch.save({"state_dict": DensityNet().state_dict()}, p.BASE)
    checksum = hashlib.sha256(p.BASE.read_bytes()).hexdigest()
    for seed in p.SEEDS:
        torch.save(
            {"head": density_head().state_dict(), "seed": seed, "sha256": checksum},
            f"runtime/phase4-{seed}.pt",
        )
    p.package()
    model = DensityEstimator(p.BASE, p.CANDIDATE)
    assert len(model.heads) == 3
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    cost = profile(model, [frame], warmup=0)
    assert cost["conv_flops"] == 2 * cost["conv_macs"] > 0
    assert cost["active_parameters"] > 0
    assert model.predict(frame)["count"] >= 0
    p.BASE.write_bytes(b"changed")
    with pytest.raises(ValueError):
        p.package()


def test_reject_corrupt_cache(monkeypatch):
    x = torch.ones(1, 48, 64, 96)
    y = torch.zeros(1, 48, 64)
    monkeypatch.setattr(p, "load", lambda *args: (x, y, np.array([1])))
    with pytest.raises(ValueError, match="counts disagree"):
        p.checked_data("train_data", 1)
    y[0, 0, 0] = 1
    p.checked_data("train_data", 1)
    x[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        p.checked_data("train_data", 1)
