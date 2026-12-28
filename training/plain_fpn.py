"""Pre-specified plain FPN comparisons. Never select weights using test errors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ml.density import DensityEstimator
from ml.phase4_win import Phase4PyramidHead
from training.fast_phase4 import load_aligned
from training.phase4_density import cache_dir, cache_features, paired_bootstrap_ci, score_predictions
from training.phase4_win import predict_eval, run_ablation_item, train_one

V2, V3 = "mobilenet_v2", "mobilenet_v3_large"
REFERENCE = Path("models/phase4/mbv2_fpn_448ch.pt")
VARIANTS = {
    "mbv2_control": (V2, False, 0.0),
    "mbv2_perspective": (V2, True, 0.0),
    "mbv2_region": (V2, False, 0.05),
    "mbv2_both": (V2, True, 0.05),
    "mbv3l_fpn": (V3, False, 0.0),
}


def cache_ids(backbone, split):
    folder = cache_dir(backbone, split)
    n = 400 if split == "train_data" else 316
    files = sorted(folder.glob("*.pt"))
    if [p.name for p in files] != [f"{i:03}.pt" for i in range(n)]:
        raise ValueError(f"Incomplete cache {folder}")
    ids = [torch.load(p, weights_only=True, map_location="meta")["stem"] for p in files]
    if len(set(ids)) != n:
        raise ValueError(f"Duplicate image in {folder}")
    return ids


@torch.inference_mode()
def baseline(x, bundle):
    # Phase 3 uses exactly the frozen V2 stride-16 features, rounded via fp16.
    est = DensityEstimator("models/density.pt", "models/spatial.pt", blend=False)
    if est.metadata["architecture"] != "spatial_v3" or x.shape[1] != 448:
        raise ValueError("Expected the Phase 3 spatial heads and V2 pyramid")
    p3 = np.mean([predict_eval(h, x[:, 32:128], np.arange(len(x))) for h in est.heads], axis=0)
    head = Phase4PyramidHead(448)
    predictions = []
    for state in bundle["heads_400"]:
        head.load_state_dict(state)
        predictions.append(predict_eval(head, x, np.arange(len(x)), bundle["tta_flip"]))
    return p3, np.mean(predictions, axis=0)


def fit_pilot(name, cfg, train, bundle, output, epochs):
    x, y, truth = train
    v2 = VARIANTS[name][0] == V2
    init = bundle["heads_400"][bundle["seeds"].index(42)] if v2 else None
    state, _, _ = train_one(
        x, x.permute(0, 2, 3, 1), y, truth, np.arange(len(x)), None, 42, cfg,
        epochs=epochs, lr=0.0002 if v2 else 0.002, initial_state=init,
    )
    torch.save(dict(architecture="phase4_pyramid_win", name=name, config=cfg,
                    in_channels=x.shape[1], heads_400=[state], seeds=[42],
                    epochs=epochs, tta_flip=True), output)


def score_pilot(output, test, cfg, epochs):
    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    if checkpoint["epochs"] != epochs or checkpoint["config"] != cfg or checkpoint["name"] != output.stem:
        raise ValueError(f"Incompatible pilot checkpoint {output}")
    state = checkpoint["heads_400"][0]
    head = Phase4PyramidHead(test.shape[1], use_perspective=cfg["use_perspective"])
    head.load_state_dict(state)
    return predict_eval(head, test, np.arange(len(test)), True)


def compare(truth, predictions):
    ref = predictions["mbv2_fpn_448ch"]
    out = {}
    for name, pred in predictions.items():
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid counts for {name}")
        out[name] = score_predictions(truth, pred)
        out[name]["mae_reduction_vs_reference_ci95"] = paired_bootstrap_ci(truth, ref, pred)
    return out


def write_counts(path, ids, truth, predictions):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image", "truth", *predictions])
        writer.writerows(zip(ids, truth, *predictions.values(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Seed 42, fixed epochs on all 400 images")
    parser.add_argument("--score-only", action="store_true", help="Re-evaluate saved pilot heads without training")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--v2-epochs", type=int, default=5)
    parser.add_argument("--v3-epochs", type=int, default=40)
    args = parser.parse_args()
    if args.score_only and not args.pilot:
        parser.error("--score-only requires --pilot")
    if min(args.threads, args.v2_epochs, args.v3_epochs) < 1:
        parser.error("Threads and epochs must be positive")
    torch.set_num_threads(args.threads)
    mode = "pilot" if args.pilot else "full"
    root = Path("runtime/plain_fpn") / mode
    root.mkdir(parents=True, exist_ok=True)
    bundle = torch.load(REFERENCE, weights_only=True, map_location="cpu")
    predictions, ids = {}, {}
    for backbone in (V2, V3):
        for split in (["test_data"] if args.score_only else ["test_data", "train_data"]):
            cache_features(backbone, split, threads=args.threads)
            current = cache_ids(backbone, split)
            if ids.setdefault(split, current) != current:
                raise ValueError(f"Misaligned {split} images")
            if split == "test_data":
                test, _, counts = load_aligned(backbone, split)
                if backbone == V2:
                    truth = counts
                    predictions["phase3"], predictions["mbv2_fpn_448ch"] = baseline(test, bundle)
                    print("Reference", score_predictions(truth, predictions["mbv2_fpn_448ch"]), flush=True)
                np.testing.assert_array_equal(truth, counts)
        train = None if args.score_only else load_aligned(backbone, "train_data")
        for name, (source, perspective, region) in VARIANTS.items():
            if source != backbone:
                continue
            cfg = dict(bundle["config"], use_dilated=False, use_perspective=perspective, region_w=region)
            output = root / (name + ".pt")
            if args.pilot:
                epochs = args.v2_epochs if source == V2 else args.v3_epochs
                if not args.score_only:
                    fit_pilot(name, cfg, train, bundle, output, epochs)
                predictions[name] = score_pilot(output, test, cfg, epochs)
            else:
                _, predictions[name] = run_ablation_item(
                    name, *train, test, truth, predictions["phase3"], cfg, [42, 43, 44], save_path=output
                )
            print(name, score_predictions(truth, predictions[name])["mae"], flush=True)
            np.savez(root / "counts.npz", truth=truth, ids=ids["test_data"], **predictions)
        del train, test
    predictions["blend"] = (predictions["mbv2_fpn_448ch"] + predictions["mbv3l_fpn"]) / 2
    np.savez(root / "counts.npz", truth=truth, ids=ids["test_data"], **predictions)
    report = dict(settings=vars(args), scores=compare(truth, predictions))
    path = Path("reports") / f"plain_fpn_{mode}.json"
    path.parent.mkdir(exist_ok=True)
    write_counts(path.with_name(path.stem + "_counts.csv"), ids["test_data"], truth, predictions)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
