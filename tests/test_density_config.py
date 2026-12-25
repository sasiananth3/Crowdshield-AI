import os
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.density_config import density_checkpoint


class DensityConfigTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_default_and_overrides(self):
        root = Path("project")
        default = root / "models/phase4/mbv2_fpn_448ch.pt"
        original = root / "models/density.pt"
        self.assertEqual(density_checkpoint(root), (default, True))
        os.environ["CROWDSHIELD_HEADS"] = "spatial.pt"
        self.assertEqual(density_checkpoint(root), (original, False))
        os.environ["CROWDSHIELD_DENSITY"] = "custom.pt"
        self.assertEqual(density_checkpoint(root), (Path("custom.pt"), False))
        os.environ["CROWDSHIELD_PHASE4_CKPT"] = "other.pt"
        self.assertEqual(density_checkpoint(root), (Path("other.pt"), True))

    @patch.dict(os.environ, {"CROWDSHIELD_PHASE4_CKPT": ""}, clear=True)
    def test_explicit_opt_out(self):
        self.assertEqual(density_checkpoint(Path(".")), (Path("models/density.pt"), False))
