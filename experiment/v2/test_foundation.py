import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e2"))
import foundation


class FoundationTests(unittest.TestCase):
    def test_resampling_keeps_full_curve_and_masks_unobserved_tail(self):
        x = np.zeros((2, 961, 3), dtype=np.float32)
        x[:, :, 0] = np.arange(961)
        x[0, :, 2] = 1
        x[1, :500, 2] = 1
        values, mask = foundation.prepare_curves(x)
        self.assertEqual(values.shape, (2, 512))
        self.assertEqual(values[0, 0], 0)
        self.assertEqual(values[0, -1], 960)
        self.assertTrue(mask[0].all())
        self.assertTrue(mask[1, 0])
        self.assertFalse(mask[1, -1])

    def test_probe_uses_only_training_rows_for_scaling(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(100, 8))
        labels = np.tile(np.arange(9), 12)[:100]
        fit = np.arange(90)
        held = np.arange(90, 100)
        first = foundation.fit_probe(features, labels, fit, held, 42)
        changed = features.copy()
        changed[held] += 1000
        # Training parameters should be identical when held-out inputs change.
        scaler = foundation.StandardScaler()
        with patch("foundation.StandardScaler", return_value=scaler):
            foundation.fit_probe(changed, labels, fit, held, 42)
            np.testing.assert_allclose(scaler.mean_, features[fit].mean(axis=0))
        self.assertEqual(first.shape, (10, 9))
        np.testing.assert_allclose(first.sum(1), 1, atol=1e-6)

    def test_checkpoint_rejects_wrong_weights(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "model.safetensors").write_bytes(b"not weights")
            with patch.dict("os.environ", {"MOMENT_MODEL_PATH": directory}):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    foundation.checkpoint("moment")


if __name__ == "__main__":
    unittest.main()
