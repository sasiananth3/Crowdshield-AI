"""Compare Phase 2 with Phase 3 on aligned Part B feature maps."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ml.density import DensityEstimator
from ml.phase3 import density_head
from training.cached_density import load, predict, samples
from training.evaluate_density_v2 import scores
from training.phase3_cached import counts


def legacy_counts():
    original = DensityEstimator("models/density.pt")
    baseline = np.array(
        [original.predict(rgb[:, :, ::-1])["count"] for rgb, _ in samples("test_data")]
    )
    np.save("runtime/legacy.npy", baseline)


def evaluate():
    torch.set_num_threads(1)
    x, _, truth = load("test_data", 316)
    ids = np.arange(len(truth))
    legacy = np.load("runtime/legacy.npy")
    phase2 = DensityEstimator("models/density.pt", "models/native.pt")
    prior = np.mean([predict(m, x, ids) for m in phase2.heads], axis=0)
    heads = []
    outputs = []
    runs = []
    for seed in (42, 43, 44):
        record = torch.load(
            f"runtime/spatial-{seed}.pt", map_location="cpu", weights_only=True
        )
        model = density_head()
        weights = record.pop("head")
        model.load_state_dict(weights)
        heads.append(weights)
        pred = counts(model, x, ids)
        outputs.append(pred)
        runs.append(dict(**record, test=scores(truth, pred)))
    avg = np.mean(outputs, axis=0)
    prev = (prior + legacy) / 2
    blend = (avg + legacy) / 2
    result = dict(
        dataset="ShanghaiTech Part B",
        train=320,
        validation=80,
        refit=400,
        phase2=scores(truth, prev),
        runs=runs,
        phase3_with_legacy=scores(truth, blend),
        phase3_spatial=scores(truth, avg),
    )
    for name, output in (("phase3_with_legacy", blend), ("phase3_spatial", avg)):
        result[name]["reduction_percent_vs_phase2"] = {
            k: 100 * (1 - result[name][k] / result["phase2"][k])
            for k in ("mae", "rmse")
        }
        rng = np.random.default_rng(42)
        change = np.abs(prev - truth) - np.abs(output - truth)
        delta = rng.choice(change, size=(10000, len(change))).mean(1)
        result[name]["paired_mae_improvement_95pct_bootstrap"] = np.quantile(
            delta, [0.025, 0.975]
        ).tolist()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/phase3.json").write_text(json.dumps(result, indent=2))
    torch.save(
        dict(
            architecture="spatial_v3",
            sha256=hashlib.sha256(Path("models/density.pt").read_bytes()).hexdigest(),
            heads=heads,
        ),
        "models/spatial.pt",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    legacy_counts()
    evaluate()
