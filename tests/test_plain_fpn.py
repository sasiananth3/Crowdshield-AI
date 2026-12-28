import numpy as np
import pytest
import torch

from ml.phase4_win import Phase4PyramidHead
from training.phase4_win import loss_fn, train_one
from training.plain_fpn import compare, cache_ids


def test_perspective_warm_start_preserves_outputs():
    torch.manual_seed(12)
    head = Phase4PyramidHead(4).eval()
    x = torch.randn(2, 4, 12, 12)
    state, _, _ = train_one(
        x, x.permute(0, 2, 3, 1), torch.zeros(2, 12, 12), np.zeros(2),
        np.arange(2), None, 42, {"use_perspective": True}, epochs=0,
        initial_state=head.state_dict(),
    )
    candidate = Phase4PyramidHead(4, use_perspective=True).eval()
    candidate.load_state_dict(state)
    torch.testing.assert_close(candidate(x), head(x))


def test_region_penalty_detects_cancelling_local_errors():
    target = torch.ones(1, 8, 8)
    pred = torch.zeros(1, 1, 8, 8)
    pred[:, :, :4] = 2.0
    assert pred.sum() == target.sum()
    assert loss_fn(pred, target, region_w=0.05) > loss_fn(pred, target)


def test_paired_reduction_and_invalid_counts():
    truth = np.array([1.0, 10.0, 201.0])
    preds = {"mbv2_fpn_448ch": truth + 2, "new": truth}
    assert compare(truth, preds)["new"]["mae_reduction_vs_reference_ci95"] == [2, 2]
    with pytest.raises(ValueError, match="Invalid counts"):
        compare(truth, {**preds, "new": np.array([np.nan] * 3)})


def test_incomplete_cache_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Incomplete cache"):
        cache_ids("mobilenet_v2", "test_data")


def test_detector_restores_threads_after_predictor_setup():
    from types import SimpleNamespace
    from ml.detection import PersonDetector

    def track(*args, **kwargs):
        torch.set_num_threads(2)
        return [SimpleNamespace(boxes=None)]

    detector = PersonDetector.__new__(PersonDetector)
    detector.model = SimpleNamespace(track=track)
    detector.device, detector.confidence, detector.imgsz = "cpu", 0.25, 640
    initial = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        assert detector.detect(None) == []
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(initial)


def test_saved_pilot_can_be_scored_without_retraining(tmp_path):
    from training.plain_fpn import fit_pilot, score_pilot

    cfg = dict(mid_ch=64, use_perspective=False, region_w=0.0, patch_sizes=[12])
    x = torch.randn(3, 5, 12, 12)
    train = (x, torch.zeros(3, 12, 12), np.zeros(3))
    path = tmp_path / "mbv3l_fpn.pt"
    fit_pilot(path.stem, cfg, train, {}, path, 1)
    scores = score_pilot(path, x, cfg, 1)
    assert scores.shape == (3,) and np.isfinite(scores).all()
    with pytest.raises(ValueError, match="Incompatible"):
        score_pilot(path, x, cfg, 2)


def test_block_intervals():
    from training.validation_summary import block_interval

    assert block_interval([2.0] * 10, 5) == [2.0, 2.0]
    assert block_interval([100.0] * 12, 4, fps=True) == [10.0, 10.0]
    with pytest.raises(ValueError):
        block_interval([], 4)
