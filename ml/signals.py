"""Zone boundary crossings require the same tracked identity on both sides."""

import math
from collections import deque


class Signals:
    def __init__(self):
        self.previous = {}
        self.last = None
        self.history = deque(maxlen=600)

    def observe(self, detections, selected, density, timestamp, weight=0):
        inside = {d["track_id"] for d in selected}
        current = {
            d["track_id"]: (
                (d["box"][0] + d["box"][2]) / 2,
                d["box"][3],
                d["track_id"] in inside,
            )
            for d in detections
            if d["track_id"] is not None
        }
        dt = timestamp - self.last if self.last is not None else 0
        entered = exited = 0
        vectors = []
        if 0 < dt <= 3:
            for key in current.keys() & self.previous.keys():
                x, y, here = current[key]
                a, b, was = self.previous[key]
                entered += int(here and not was)
                exited += int(was and not here)
                if here:
                    vectors.append(((x - a) / dt, (y - b) / dt))
        self.previous, self.last = current, timestamp
        n = len(selected)
        confidence = sum(d["confidence"] for d in selected) / n if n else None
        valid = density is not None and math.isfinite(density) and density >= 0
        disagreement = abs(density - n) / max(1, n, density) if valid else None
        # Operator-provided prior, attenuated when signals disagree.
        w = weight * (1 - 0.5 * disagreement) if valid else 0
        if confidence is not None:
            w = w / (w + (1 - w) * max(0.2, confidence))
        fused = n * (1 - w) + density * w if valid else float(n)
        self.history.append((timestamp, fused))
        recent = [(t, c) for t, c in self.history if timestamp - t <= 10]
        slope = None
        if timestamp - recent[0][0] >= 2:
            t0 = sum(t for t, c in recent) / len(recent)
            slope = sum((t - t0) * c for t, c in recent) / sum(
                (t - t0) ** 2 for t, c in recent
            )
        dx, dy = (
            sum(v[i] for v in vectors) / len(vectors) if vectors else None
            for i in (0, 1)
        )
        return dict(
            entered=entered,
            exited=exited,
            inflow_per_s=entered / dt if vectors or exited else None,
            outflow_per_s=exited / dt if vectors or exited else None,
            vx=dx,
            vy=dy,
            detector_confidence=confidence,
            density_weight=w,
            estimated_count=round(fused, 2),
            disagreement=disagreement,
            reliability="density unavailable"
            if not valid
            else "signals disagree"
            if disagreement > 0.35
            else "uncalibrated",
            trend_forecasts_s={
                str(h): round(max(0, fused + h * slope), 1)
                if slope is not None
                else None
                for h in (3, 10)
            },
        )


RUNTIME_NAMES = [
    "count",
    "delta",
    "density_mean",
    "density_peak",
    "kinematics",
    "inflow",
    "outflow",
    "vx",
    "vy",
    "speed",
    "reversals",
    "stalled",
    "motion_available",
    "density_available",
]


def runtime_features(features, flow, motion, density_count):
    return [
        *features,
        *(flow[k] or 0.0 for k in ("inflow_per_s", "outflow_per_s", "vx", "vy")),
        *(
            motion.get(k) or 0.0
            for k in ("mean_speed_normalized", "reversal_fraction", "stalled_fraction")
        ),
        float(motion["motion_available"]),
        float(density_count is not None),
    ]
