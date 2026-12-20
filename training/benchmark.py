"""Compare three independently refitted heads with the bundled baseline."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ml.density import DensityEstimator
from ml.native import compact_head
from training.cached_density import load, predict, samples
from training.evaluate_density_v2 import scores


def main():
    torch.set_num_threads(1)
    heads = []
    runs = []
    for seed in (42, 43, 44):
        data = json.loads(Path(f"runtime/head-{seed}.json").read_text())
        model = compact_head()
        model.load_state_dict({k: torch.tensor(v) for k, v in data.pop("head").items()})
        heads.append(model.eval())
        runs.append(data)
    x, _, y = load("test_data", 316)
    outputs = np.stack([predict(head, x, np.arange(len(y))) for head in heads])
    for run, pred in zip(runs, outputs):
        run["test"] = scores(y, pred)
    original = DensityEstimator("models/density.pt")
    baseline = np.array(
        [original.predict(rgb[:, :, ::-1])["count"] for rgb, _ in samples("test_data")]
    )
    ensemble = outputs.mean(0)
    result = dict(
        dataset="ShanghaiTech Part B",
        train=320,
        validation=80,
        refit=400,
        protocol="Frozen native ImageNet features, compact head. Count intervals exclude upper bound.",
        baseline=scores(y, baseline),
        runs=runs,
        mean={k: float(np.mean([r["test"][k] for r in runs])) for k in ("mae", "rmse")},
        ensemble=scores(y, ensemble),
        blend=scores(y, (ensemble + baseline) / 2),
    )
    result["mae_reduction_percent"] = 100 * (
        1 - result["ensemble"]["mae"] / result["baseline"]["mae"]
    )
    result["blend_mae_reduction_percent"] = 100 * (
        1 - result["blend"]["mae"] / result["baseline"]["mae"]
    )
    Path("reports").mkdir(exist_ok=True)
    Path("reports/native_density.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    torch.save(
        dict(
            sha256=hashlib.sha256(Path("models/density.pt").read_bytes()).hexdigest(),
            heads=[m.state_dict() for m in heads],
        ),
        "runtime/native.pt",
    )


if __name__ == "__main__":
    main()
