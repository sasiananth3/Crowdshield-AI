from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from training import count_cv as cv
from training.count_model import crop, Counter, objective
from training.count_metrics import summarize


def test_fold_coverage():
    rows = [(Path(str(i)), range(i)) for i in range(400)]
    groups = cv.folds(rows)
    assert groups == cv.folds(rows)
    assert [len(g) for g in groups] == [80] * 5
    assert sorted(sum(groups, [])) == list(range(400))


@pytest.mark.parametrize("flip", [False, True])
def test_mass(flip):
    im = Image.new("RGB", (640, 512))
    points = np.array([[-2, 0], [0, 0], [319.99, 319], [320, 320], [641, 513]])
    for x, n in [(0, 3), (320, 0)]:
        _, target = crop(im, points, x, 0, 320, flip)
        assert target.sum().item() == pytest.approx(n)
    assert crop(im, points, 320, 192, 320, flip)[1].sum().item() == pytest.approx(2)


def test_gradient_and_counts():
    model = Counter(False)
    out = model(torch.randn(2, 3, 64, 96))
    assert out.shape == (2, 1, 8, 12)
    objective(out, torch.zeros_like(out)).backward()
    assert next(model.backbone.parameters()).grad.abs().sum() > 0
    assert objective(torch.ones(2, 1, 2, 2), torch.zeros(2, 1, 2, 2)).item() == pytest.approx(4.2)


def test_summary():
    r = summarize(list("abc"), [49, 50, 200], [50, 49, 201], True)
    assert [s["n"] for s in r["density"].values()] == [1, 1, 1]
    assert r["ci95"]["rmse"] == [1., 1.]
    assert r["worst"][1]["error"] == -1


def test_selection_and_gate():
    rows = [(Path(str(i)), range(100)) for i in range(400)]
    r = cv.select(rows, np.array([[90.] * 400, [110.] * 400, [103.] * 400]))
    assert r["best_single"] == "44" and r["selected"] == "ensemble" and r["eligible"]
    for mae, rmse in [(9.8, 12), (8, 16.5)]:
        assert not cv.passed(dict(mae=mae, rmse=rmse))
    with pytest.raises(SystemExit):
        cv.final(None, None, {"eligible": False}, "hash")


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "DEVICE", "cpu")
    monkeypatch.setattr(cv, "Counter", lambda pretrained: Counter(False))
    monkeypatch.setattr(cv, "EPOCHS", 1)
    path = tmp_path / "example.jpg"
    Image.new("RGB", (512, 512)).save(path)
    rows = [(path, np.array([[250, 240]]))]
    ckpt = tmp_path / "model.pt"
    first = cv.fit(rows, 42, ckpt)
    second = cv.fit(rows, 42, ckpt)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


def test_final_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "RUN", tmp_path)
    monkeypatch.setattr(cv, "FINAL", tmp_path / "final.json")
    monkeypatch.setattr(cv, "fit", lambda *a: None)
    monkeypatch.setattr(cv, "records", lambda *a: [(Path("x"), range(10))])
    monkeypatch.setattr(cv, "infer", lambda *a: np.array([[9.], [11.], [10.]]))
    result = dict(eligible=True, selected="ensemble", best_single="42")
    cv.final(None, [], result, "hash")
    with pytest.raises(FileExistsError):
        cv.final(None, [], result, "hash")
