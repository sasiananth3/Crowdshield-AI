"""Summarize a completed demo from local SQLite without exporting frames or names."""

import argparse
import sqlite3
from pathlib import Path
import json
import numpy as np


def measure(path, job_id=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    with sqlite3.connect(path) as db:
        row = (
            db.execute("SELECT data FROM jobs WHERE id=?", (job_id,)).fetchone()
            if job_id
            else db.execute(
                "SELECT data FROM jobs ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        )
        if not row:
            raise ValueError("No job")
        job = json.loads(row[0])

        def records(table):
            return [
                json.loads(r[0])
                for r in db.execute(
                    f"SELECT data FROM {table} WHERE job_id=?", (job["id"],)
                )
            ]

        samples = records("samples")
        alerts = records("alerts")
    if not samples:
        raise ValueError("No processed samples")
    receipt = [r["delivery_ms"] for r in alerts if "delivery_ms" in r]
    return {
        **{
            k: job.get(k)
            for k in (
                "device",
                "width",
                "height",
                "density_model",
                "sample_fps",
                "processing_fps",
                "processed_samples",
                "forecast_mode",
                "enable_pose",
            )
        },
        "input": "live" if job.get("camera") else "recorded",
        "inference_p95_ms": float(
            np.quantile([s["inference_ms"] for s in samples], 0.95)
        ),
        "alerts": len(alerts),
        "receipts": len(receipt),
        "receipt_ms": receipt,
        "delivery_p95_ms": float(np.quantile(receipt, 0.95)) if receipt else None,
        "scope": "Decoded triggering frame to first operator UI rendering callback received by server. Excludes camera transport and persistence. Processing FPS excludes model initialization.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path("runtime/crowdshield.sqlite3"))
    p.add_argument("--job")
    args = p.parse_args()
    print(json.dumps(measure(args.db, args.job), indent=2))
