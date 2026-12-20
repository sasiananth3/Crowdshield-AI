"""Shared zone inputs for online inference and training."""

import numpy as np

from ml.density import density_count_in_polygon
from ml.risk import _box_kinematic_score


def zone_inputs(selected, motion, poses, estimate, polygon):
    ids = {item["track_id"] for item in selected if item["track_id"] is not None}
    valid = [
        p["kinematic_score"]
        for p in poses
        if p["track_id"] in ids and p.get("kinematic_score") is not None
    ]
    pose = float(np.mean(valid)) if valid else None
    count = len(selected)
    kinematic = pose if pose is not None else _box_kinematic_score(motion, 1)
    density = None
    mean = peak = float(count)
    if estimate is not None:
        grid = estimate["map"]
        density = density_count_in_polygon(grid, polygon)
        # Equal-area subregions of this zone's bounding rectangle.
        a, b = np.min(polygon, axis=0)
        c, d = np.max(polygon, axis=0)
        r, s = np.indices(grid.shape)
        groups = 2 * ((r + 0.5) / grid.shape[0] >= (b + d) / 2).astype(int) + (
            (s + 0.5) / grid.shape[1] >= (a + c) / 2
        )
        masses = [
            density_count_in_polygon(grid * (groups == i), polygon) for i in range(4)
        ]
        mean, peak = density / 4, max(masses)
    return density, pose, [count, 0, mean, peak, kinematic]
