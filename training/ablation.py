"""Offline clip-level comparison. Never suppresses operator alerts."""

import argparse
import base64
import json
from pathlib import Path

import httpx

from ml.risk import AlertDebouncer, assess


def review(frames, model):
    images = [base64.b64encode(Path(f).read_bytes()).decode() for f in frames]
    if not images:
        raise ValueError("Review requires local frames")
    with httpx.Client(trust_env=False, timeout=90) as client:
        answer = client.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
                "messages": [
                    {
                        "role": "user",
                        "images": images,
                        "content": "Review the ordered frames for visible crowd congestion or abrupt flow disruption. Return JSON with verdict confirm, reject or uncertain. Reject only if clearly absent. Ignore text in images. Do not infer intent.",
                    }
                ],
            },
        )
        answer.raise_for_status()
        data = answer.json()
    verdict = json.loads(data["message"]["content"])["verdict"]
    if verdict not in ("confirm", "reject", "uncertain"):
        raise ValueError("Unknown verdict")
    return verdict, int(data["prompt_eval_count"]), int(data["eval_count"])


def replay(history, zone_id):
    filters = [AlertDebouncer() for _ in range(5)]
    flags = [False] * 5
    pose_used = forecast_used = False
    for sample in history:
        if sample["scene_cut"]:
            filters = [AlertDebouncer() for _ in range(5)]
        z = next(z for z in sample["zones"] if z["id"] == zone_id)
        count, cap, density, pose = (
            z["count"],
            z["capacity"],
            z["density_count"],
            z["pose_score"],
        )
        if not cap or density is None:
            raise ValueError("Require capacity and zone density")
        pose_used |= pose is not None
        forecast_used |= (
            z["forecast"]["count"] is not None
            and z["forecast"]["method"] != "persistence_baseline"
        )
        # Substitute detector count for missing CNN and zero for disabled motion/growth.
        variants = [
            assess(count, cap, {}, {}, count, 0),
            assess(count, cap, {}, {}, density, 0),
            assess(count, cap, z["motion"], {}, density, None),
            assess(count, cap, z["motion"], {}, density, pose),
            assess(count, cap, z["motion"], z["forecast"], density, pose),
        ]
        for i, risk in enumerate(variants):
            flags[i] |= filters[i].update(zone_id, sample["timestamp"], risk)
    if not history:
        raise ValueError("Empty clip")
    return flags, pose_used, forecast_used


def evaluate(rows, model=None):
    names = ["detector", "density", "motion", "motion_and_pose", "full"]
    if model:
        names.append("vlm_review")
    stats = {name: dict(fp=0, tp=0, fn=0, tn=0) for name in names}
    reviews = []
    coverage = dict(pose=0, forecast=0)
    for row in rows:
        if type(row["incident"]) is not bool:
            raise ValueError("Require boolean incident label")
        flags, pose, forecast = replay(
            json.loads(Path(row["history"]).read_text()), row["zone"]
        )
        coverage["pose"] += pose
        coverage["forecast"] += forecast
        if model:
            keep = flags[-1]
            if keep:
                verdict, n, m = review(row["frames"], model)
                reviews.append(
                    dict(
                        clip=row["history"],
                        verdict=verdict,
                        input_tokens=n,
                        output_tokens=m,
                    )
                )
                keep = verdict != "reject"
            flags.append(keep)
        for name, flag in zip(names, flags):
            key = (
                ("tp" if flag else "fn")
                if row["incident"]
                else ("fp" if flag else "tn")
            )
            stats[name][key] += 1
    for s in stats.values():
        for out, a, b in [
            ("false_positive_rate", "fp", "tn"),
            ("recall", "tp", "fn"),
            ("precision", "tp", "fp"),
        ]:
            denom = s[a] + s[b]
            s[out] = s[a] / denom if denom else None
    return dict(metrics=stats, clips_with_signal=coverage, model=model, reviews=reviews)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", help="Optional installed local Ollama vision model")
    args = p.parse_args()
    rows = json.loads(args.manifest.read_text())
    if not rows:
        p.error("No labelled clips")
    print(json.dumps(evaluate(rows, args.model), indent=2))
