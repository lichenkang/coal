import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from mfcs_model import LearnableSmoother, MFCSNet
from run_mfcs import run


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_smoothing_ignores_padding_and_preserves_constant(self):
        smoother = LearnableSmoother(kernel_size=5)
        mask = torch.tensor([[[1., 1., 1., 0., 0.]]])
        curve = torch.tensor([[[2., 2., 2., 100., -50.]]])
        trend, residual = smoother(curve, mask)
        torch.testing.assert_close(trend, 2 * mask)
        torch.testing.assert_close(residual, torch.zeros_like(mask))

    def test_shapes_padding_invariance_and_gradients(self):
        model = MFCSNet(width=8, heads=2, dropout=0)
        model.eval()
        curves = torch.randn(2, 3, 73)
        curves[:, 2] = 1
        curves[0, 2, 45:] = 0
        changed = curves.clone()
        changed[0, :2, 45:] = 1000
        result = model(curves)
        changed_result = model(changed)
        self.assertEqual(result["class_logits"].shape, (2, 9))
        self.assertEqual(result["trend_logits"].shape, (2, 5))
        self.assertEqual(result["oscillation_logits"].shape, (2, 6))
        torch.testing.assert_close(result["class_logits"], changed_result["class_logits"])
        loss = (F.cross_entropy(result["class_logits"], torch.tensor([0, 1]))
                + F.cross_entropy(result["trend_logits"], torch.tensor([0, 1]))
                + F.cross_entropy(result["oscillation_logits"], torch.tensor([0, 1])))
        loss.backward()
        self.assertTrue(torch.isfinite(model.smoother.half_logits.grad).all())
        self.assertGreater(model.smoother.half_logits.grad.abs().sum().item(), 0)
        self.assertIsNotNone(model.trend_to_oscillation.in_proj_weight.grad)

    def test_empty_observation_rejected(self):
        model = MFCSNet(width=8, heads=2)
        with self.assertRaisesRegex(ValueError, "observed point"):
            model(torch.zeros(1, 3, 20))

    def test_training_evaluation_and_saved_probabilities(self):
        rng = np.random.default_rng(4)
        n_train, n_test, length = 45, 9, 48
        x = rng.normal(size=(n_train + n_test, length, 3)).astype(np.float32)
        x[:, :, 2] = 1
        data = {
            "X": x,
            "ids": np.arange(n_train + n_test),
            "y": np.arange(n_train + n_test) % 9,
            "groups": np.array([f"g{i}" for i in range(n_train + n_test)]),
            "cases": np.array([f"c{i}" for i in range(n_train + n_test)]),
            "splits": np.array(["train"] * n_train + ["test"] * n_test),
        }
        args = argparse.Namespace(
            device="cpu", seeds=[42], width=8, no_cross_attention=False,
            epochs=1, patience=1, lr=0.001, batch_cases=16,
            eval_batch_size=16, aux_weight=0.2, evaluate_test=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            run(data, args, path)
            self.assertTrue((path / "seed_42_validation.pt").is_file())
            self.assertTrue((path / "seed_42_refit.pt").is_file())
            import csv
            with (path / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), n_test * 2)
            for row in rows:
                probabilities = [float(value) for key, value in row.items()
                                 if key.startswith("prob_")]
                self.assertEqual(len(probabilities), 9)
                self.assertAlmostEqual(sum(probabilities), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
