"""Resolve the same density checkpoint for video jobs and the health endpoint."""

import os
from pathlib import Path


def density_checkpoint(root: Path) -> tuple[Path, bool]:
    """Return the checkpoint path and whether it uses the Phase 4 loader."""
    phase4 = os.getenv("CROWDSHIELD_PHASE4_CKPT")
    if phase4:
        return Path(phase4), True
    legacy = os.getenv("CROWDSHIELD_DENSITY")
    if legacy or os.getenv("CROWDSHIELD_HEADS") or phase4 == "":
        return Path(legacy or root / "models/density.pt"), False
    return root / "models/phase4/mbv2_fpn_448ch.pt", True
