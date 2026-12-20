import hashlib

import numpy as np
import pytest
import torch

from ml.density import DensityEstimator, DensityNet
from ml.phase3 import density_head
from training.finetune_phase3 import initialize
from training.phase3_cached import counts
from training.train_density_v2 import crop_sample


def test_spatial_inference_uses_cached_layout(tmp_path):
    from ml.native import native

    base = tmp_path / "base.pt"
    weights = tmp_path / "heads.pt"
    net = DensityNet().eval()
    torch.save({"state_dict": net.state_dict()}, base)
    head = density_head().eval()
    torch.save(
        dict(
            architecture="spatial_v3",
            heads=[head.state_dict()],
            sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
        ),
        weights,
    )
    rgb = np.random.default_rng(4).integers(0, 256, (91, 123, 3), dtype=np.uint8)
    with torch.no_grad():
        features = net.backbone(native(rgb)[None]).half().movedim(1, -1)
    actual = DensityEstimator(base, weights).predict(rgb[:, :, ::-1])
    assert actual["count"] == pytest.approx(counts(head, features, np.array([0]))[0])
    assert (actual["map"] >= 0).all()


def test_finetune_scope_and_runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    torch.save({"state_dict": DensityNet().state_dict()}, "models/density.pt")
    net = initialize(density_head().state_dict(), 2, "cpu")
    assert not any(p.requires_grad for p in net.backbone[:-2].parameters())
    assert all(p.requires_grad for p in net.backbone[-2:].parameters())
    assert all(p.requires_grad for p in net.head.parameters())
    assert not net.head[0].training
    torch.save(
        dict(state_dict=net.state_dict(), metadata={"inference_mode": "phase3"}),
        "pilot.pt",
    )
    result = DensityEstimator("pilot.pt").predict(np.zeros((128, 192, 3), np.uint8))
    assert result["map"].shape == (8, 12)
    with pytest.raises(ValueError):
        initialize({}, 0, "cpu")


@pytest.mark.parametrize("size", [192, 224, 256, 288, 320])
def test_multiscale_preserves_mass(size):
    image, target, n = crop_sample(
        np.ones((230, 230, 3), np.uint8),
        np.array([[110.0, 114.0], [120.0, 119.0]]),
        np.random.default_rng(1),
        size=size,
    )
    assert image.shape == (3, 256, 256)
    assert target.shape == (1, 16, 16)
    assert target.sum().item() == pytest.approx(n)
    assert n == 2
