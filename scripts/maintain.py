"""Offline maintenance. Stop the server before purging. Default is backup only."""

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def maintain(root, days=None, apply=False):
    db = root / "crowdshield.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(db)
    backup = (
        root
        / "backups"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f.sqlite3")
    )
    backup.parent.mkdir(exist_ok=True)
    with sqlite3.connect(db) as src, sqlite3.connect(backup) as dst:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Invalid backup")
        if days is not None:
            if days < 1:
                raise ValueError("Specify at least one day")
            limit = datetime.now(timezone.utc) - timedelta(days=days)
            for uid, data in src.execute("SELECT id,data FROM jobs").fetchall():
                j = json.loads(data)
                if datetime.fromisoformat(j["created_at"]) >= limit or j["status"] in (
                    "processing",
                    "stopping",
                ):
                    continue
                folder = root / "jobs" / uid
                if folder.resolve().parent != (root / "jobs").resolve():
                    raise ValueError("Invalid job path")
                print("Expired", uid)
                if apply:
                    if folder.exists():
                        shutil.rmtree(folder)
                    path = Path(j.get("path", ""))
                    if path.resolve().parent == (root / "uploads").resolve():
                        path.unlink(missing_ok=True)
                    for table in ("samples", "alerts", "alert_verifications"):
                        src.execute(f"DELETE FROM {table} WHERE job_id=?", (uid,))
                    src.execute("DELETE FROM jobs WHERE id=?", (uid,))
    return backup


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runtime", type=Path, default=Path("runtime"))
    p.add_argument("--days", type=int)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        for name, digest in json.loads(
            Path("reports/checkpoints.json").read_text()
        ).items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            print("Verified", name)
    else:
        print("Database backup", maintain(args.runtime, args.days, args.apply))
