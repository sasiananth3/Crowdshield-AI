"""Evaluate one fully annotated person-only clip. Rows: frame,id,x,y,w,h in pixels, frames start at 1."""

import argparse
import json
import numpy as np
import cv2
from ml.detection import PersonDetector


def evaluate(truth, pred, n):
    from trackeval.metrics import HOTA, Identity, CLEAR

    data = dict(num_timesteps=n)
    boxes = []
    for name, rows in (("gt", truth), ("tracker", pred)):
        frames = [[] for _ in range(n)]
        identities = {}
        for frame, identity, x, y, w, h in rows:
            if (
                not np.isfinite([frame, identity, x, y, w, h]).all()
                or frame != int(frame)
                or identity != int(identity)
                or not 1 <= frame <= n
                or min(w, h) <= 0
            ):
                raise ValueError("Bad track annotation")
            frames[int(frame) - 1].append(
                (identities.setdefault(identity, len(identities)), x, y, x + w, y + h)
            )
        items = [np.array(f).reshape(-1, 5) for f in frames]
        data[name + "_ids"] = [v[:, 0].astype(int) for v in items]
        if any(len(set(v)) != len(v) for v in data[name + "_ids"]):
            raise ValueError("Duplicate identity in frame")
        data["num_" + name + "_ids"] = len(identities)
        data["num_" + name + "_dets"] = len(rows)
        boxes.append([v[:, 1:] for v in items])
    if not len(truth):
        raise ValueError("Missing annotations")
    data["similarity_scores"] = []
    for a, b in zip(*boxes):
        lo = np.maximum(a[:, None, :2], b[None, :, :2])
        hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
        inter = np.maximum(hi - lo, 0).prod(-1)
        union = (
            (a[:, 2:] - a[:, :2]).prod(-1)[:, None]
            + (b[:, 2:] - b[:, :2]).prod(-1)[None, :]
            - inter
        )
        data["similarity_scores"].append(inter / union)
    cfg = {"PRINT_CONFIG": False}
    switches = int(CLEAR(cfg).eval_sequence(data)["IDSW"])
    return dict(
        frames=n,
        HOTA=float(HOTA().eval_sequence(data)["HOTA"].mean()),
        IDF1=float(Identity(cfg).eval_sequence(data)["IDF1"]),
        IDSW=switches,
        switches_per_1000_frames=1000 * switches / n,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("truth")
    p.add_argument("--weights", default="models/yolov8n.pt")
    args = p.parse_args()
    model = PersonDetector(args.weights)
    cap = cv2.VideoCapture(args.video)
    n = 0
    tracks = []
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            n += 1
            h, w = image.shape[:2]
            for d in model.detect(image):
                if d["track_id"] is None:
                    continue
                x, y, u, v = d["box"]
                tracks.append(
                    (n, d["track_id"], x * w, y * h, (u - x) * w, (v - y) * h)
                )
    finally:
        cap.release()
    result = evaluate(np.loadtxt(args.truth, delimiter=",", ndmin=2), tracks, n)
    print(json.dumps(result))
