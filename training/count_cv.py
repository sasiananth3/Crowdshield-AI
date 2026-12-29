"""Five-fold Part B model selection. Entry point: python -m training.count_cv."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from training.count_metrics import summarize
from training.count_model import Counter, Patches, objective, predict, records

RUN = Path("runs/part_b")
REPORT = Path("reports/count_cv.json")
FINAL = Path("reports/count_final.json")
SEEDS = (42, 43, 44)
EPOCHS = 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def folds(rows):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][1]))
    rng = np.random.default_rng(42)
    blocks = np.array(order).reshape(-1, 5)
    for block in blocks:
        rng.shuffle(block)
    return blocks.T.tolist()


def fit(rows, seed, path):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Counter(pretrained=not path.exists()).to(DEVICE)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=3e-5),
                             dict(params=model.head.parameters(), lr=3e-4)],
                            weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        start = state["epoch"]
        del state
    loader = DataLoader(Patches(rows), batch_size=4, shuffle=True)
    for epoch in range(start, EPOCHS):
        torch.manual_seed(1000 * seed + epoch)
        random.seed(1000 * seed + epoch)
        total = 0.
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x.to(DEVICE)), y.to(DEVICE))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for dst, src in zip(ema.parameters(), model.parameters()):
                    dst.lerp_(src, .01)
                for dst, src in zip(ema.buffers(), model.buffers()):
                    dst.copy_(src)
            total += loss.item()
        schedule.step()
        tmp = path.with_suffix(".tmp")
        torch.save(dict(epoch=epoch + 1, model=model.state_dict(), ema=ema.state_dict(),
                        opt=opt.state_dict(), schedule=schedule.state_dict()), tmp)
        tmp.replace(path)
        print(path, epoch + 1, total / len(loader), flush=True)
    return ema


def infer(models, rows):
    values = []
    for path, _ in rows:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            values.append([predict(model, rgb, DEVICE) for model in models])
    return np.array(values).T


def score(rows, predictions, bootstrap=False):
    return summarize([p.name for p, _ in rows], [len(y) for _, y in rows],
                     predictions, bootstrap)


def passed(result):
    return result["mae"] < 9.8 and result["rmse"] < 16.5


def select(rows, predictions):
    singles = {str(seed): score(rows, p) for seed, p in zip(SEEDS, predictions)}
    candidates = dict(singles, ensemble=score(rows, predictions.mean(0)))

    def rank(key):
        m = candidates[key]
        return max(m["mae"] / 9.8, m["rmse"] / 16.5), m["mae"], key

    best = min(candidates, key=rank)
    return dict(candidates=candidates, best_single=min(singles, key=rank),
                selected=best, eligible=passed(candidates[best]))


def cross_validate(rows, groups, commit):
    preds = np.full((len(SEEDS), len(rows)), np.nan)
    for fold, ids in enumerate(groups):
        train = [r for i, r in enumerate(rows) if i not in ids]
        valid = [rows[i] for i in ids]
        for j, seed in enumerate(SEEDS):
            base = RUN / f"fold{fold}_{seed}"
            cache = base.with_suffix(".json")
            if not cache.exists():
                model = fit(train, seed, base.with_suffix(".pt"))
                save(cache, infer([model], valid)[0].tolist())
                del model
            preds[j, ids] = json.loads(cache.read_text())
    result = select(rows, preds)
    save(REPORT, dict(commit=commit, folds=groups, images=[p.name for p, _ in rows],
                      predictions=preds.tolist(), seeds=SEEDS, **result))
    print(result["selected"], result["eligible"], flush=True)
    return result


def final(root, rows, result, commit):
    if not result["eligible"]:
        raise SystemExit("Gate failed. Inspect training OOF errors only.")
    chosen = result["selected"]
    single = result["best_single"]
    seeds = SEEDS if chosen == "ensemble" else (int(single),)
    models = [fit(rows, s, RUN / f"refit_{s}.pt") for s in seeds]
    # Reserve before opening even the first test annotation. Fail closed on interruption.
    with (RUN / "test.started").open("x") as lock:
        lock.write(commit + " " + chosen)
    test = records(root, "test_data")
    predictions = infer(models, test)
    save(RUN / "test_predictions.json", dict(commit=commit, seeds=seeds,
         images=[p.name for p, _ in test], predictions=predictions.tolist()))
    main = score(test, predictions.mean(0), True)
    save(FINAL, dict(commit=commit, selected=chosen, primary=main,
                     best_single=single, single=score(test, predictions[seeds.index(int(single))], True),
                     target_met=main["mae"] <= 9.5 and main["rmse"] <= 16.,
                     bootstrap_seed=2027, draws=10000))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cv", "final"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    RUN.mkdir(exist_ok=True, parents=True)
    if FINAL.exists() or (RUN / "test.started").exists():
        raise SystemExit("Test already reserved. No further evaluation or tuning.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = ["training/count_" + name + ".py" for name in ("model", "metrics", "cv")]
    for file in files:
        if subprocess.check_output(["git", "show", "HEAD:" + file]).replace(
                b"\r\n", b"\n") != Path(file).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Commit counting code first")
    rows = records(args.root)
    groups = folds(rows)
    digest = hashlib.sha256()
    for path, points in rows:
        digest.update(path.read_bytes())
        digest.update(points.tobytes())
    manifest = dict(commit=commit, train_sha256=digest.hexdigest(), folds=groups,
                    epochs=EPOCHS, seeds=list(SEEDS), torch=str(torch.__version__), device=DEVICE)
    path = RUN / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit("Run changed. Archive old CV artifacts before a fresh experiment.")
    save(path, manifest)
    if args.mode == "final" and not REPORT.exists():
        raise SystemExit("Run cv first")
    result = cross_validate(rows, groups, commit)
    if args.mode == "final":
        final(args.root, rows, result, commit)


if __name__ == "__main__":
    main()
