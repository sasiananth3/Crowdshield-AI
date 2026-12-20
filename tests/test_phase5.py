import numpy as np
import pytest
import torch

from ml.density import DensityEstimator, DensityNet
from ml.phase5 import ContextEnsemble
from training.evaluate_phase5 import compare
from training.phase5 import PATCH, patches, split


def test_partition():
    a, b = split()
    assert len(a) == 320 and len(b) == 80
    assert sorted(np.r_[a, b]) == list(range(400))
    np.testing.assert_array_equal(a, split()[0])


def test_region_alignment():
    y = torch.arange(8 * 48 * 64, dtype=torch.float).reshape(8, 48, 64)
    x = y[..., None].expand(-1, -1, -1, 2)
    image, target = patches(x, y, np.arange(8), np.random.default_rng(5))
    assert image.shape == (8, 2, PATCH, PATCH)
    assert torch.equal(image[:, 0], target)


def test_initial_map_and_gradient():
    model = ContextEnsemble().eval()
    x = torch.randn(2, 96, 12, 17, requires_grad=True)
    pred = model(x)
    original = torch.stack([m(x.half().float()) for m in model.heads]).mean(0)
    assert torch.equal(pred, original)
    pred.mean().backward()
    assert x.grad.abs().sum() > 0
    assert model.correction[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.heads.parameters())
    with torch.no_grad():
        model.correction[-1].bias.fill_(-10)
        assert torch.all(model(x) >= original / 2)


def test_saved_checkpoint(tmp_path):
    model = DensityNet()
    model.head = ContextEnsemble()
    path = tmp_path / "phase5.pt"
    torch.save(
        {"state_dict": model.state_dict(), "metadata": {"inference_mode": "phase5"}},
        path,
    )
    estimator = DensityEstimator(path)
    pred = estimator.predict(np.zeros((65, 96, 3), np.uint8))
    assert pred["map"].shape == (5, 6)
    assert pred["count"] == pytest.approx(pred["map"].sum())
    with pytest.raises(ValueError, match="already contains"):
        DensityEstimator(path, "unused.pt")


def test_paired_comparison():
    result = compare([3, 200], [5, 202], [4, 201])
    assert result["paired_mae_reduction_95pct"] == [1, 1]
    assert result["phase5"]["by_count"]["200-inf"]["n"] == 1
    for bad in ([0], [0, float("nan")], [0, -1]):
        with pytest.raises(ValueError):
            compare([0, 0], [0, 0], bad)


def test_final_block_updates_only(tmp_path, monkeypatch):
    from ml.phase3 import density_head
    from training.phase5 import initialize

    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "runtime").mkdir()
    torch.save({"state_dict": DensityNet().state_dict()}, "models/density.pt")
    for seed in (42, 43, 44):
        torch.save(density_head().state_dict(), f"runtime/val-{seed}.pt")
    net = initialize(False)
    assert not any(p.requires_grad for p in net.backbone[:-1].parameters())
    assert all(p.requires_grad for p in net.backbone[-1].parameters())
    assert not net.training
    net(torch.randn(2, 3, 96, 96)).sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in net.backbone[-1].parameters()
    )
    assert not any(p.grad is not None for p in net.head.heads.parameters())
