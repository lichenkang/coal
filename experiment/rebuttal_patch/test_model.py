import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from model import PatchCrossTransformer, random_patch_mask
from run_experiment import fit_variant


class PatchModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)

    def test_patch_shapes_and_reconstruction_gradient(self):
        model = PatchCrossTransformer(length=65, patch_size=16, width=8, heads=2)
        inputs = torch.randn(2, 3, 65)
        inputs[:, 2] = 1
        inputs[0, 2, 50:] = 0
        patches, observed = model.patchify(inputs)
        self.assertEqual(patches.shape, (2, 3, 5, 16))
        mask = random_patch_mask(observed)
        self.assertFalse(bool((mask & ~observed.any(-1)).any()))
        logits = model(inputs)
        self.assertEqual(logits.shape, (2, 9))
        loss = model.reconstruct(inputs, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.reconstruction_head.weight.grad)
        self.assertIsNotNone(model.frequency_projection.weight.grad)

    def test_masked_input_never_reaches_encoder(self):
        model = PatchCrossTransformer(length=64, patch_size=16, width=8, heads=2,
                                      dropout=0).eval()
        inputs = torch.randn(1, 3, 64)
        inputs[:, 2] = 1
        mask = torch.tensor([[False, True, False, False]])
        altered = inputs.clone()
        altered[:, :2, 16:32] += 1000
        with torch.no_grad():
            a, _, _ = model.encode(inputs, mask)
            b, _, _ = model.encode(altered, mask)
        torch.testing.assert_close(a, b)

    def test_training_variants_on_synthetic_data(self):
        rng = np.random.default_rng(42)
        n = 54
        x = rng.normal(size=(n, 64, 3)).astype(np.float32)
        x[:, :, 2] = 1
        data = {
            "X": x, "y": np.arange(n) % 9, "ids": np.arange(n),
            "groups": np.array([f"g{i}" for i in range(n)]),
            "cases": np.array([f"c{i}" for i in range(n)]),
            "splits": np.array(["train"] * 45 + ["test"] * 9),
        }
        args = argparse.Namespace(
            patch_size=16, width=8, layers=1, lr=0.001, pretrain_epochs=1,
            epochs=1, patience=1, batch_cases=16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for variant in ["scratch", "pretrained"]:
                result = fit_variant(data, 42, variant, args, torch.device("cpu"), path)
                self.assertEqual(result["best_epoch"], 1)
                self.assertTrue((path / f"seed_42_{variant}_predictions.csv").exists())
                self.assertTrue((path / f"seed_42_{variant}.pt").exists())


if __name__ == "__main__":
    unittest.main()
