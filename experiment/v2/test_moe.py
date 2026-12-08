import sys
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v2
from moe import LinearDescriptorMoE, apply_xgb_gate, fit_xgb_gate


class MoETests(unittest.TestCase):
    def test_linear_moe_probabilities_and_gradients(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        model = LinearDescriptorMoE(136, 9)
        probs, seq, desc, gate = model(torch.randn(4, 3, 64), torch.randn(4, 136))
        self.assertEqual(probs.shape, (4, 9))
        torch.testing.assert_close(probs.sum(1), torch.ones(4))
        self.assertTrue(torch.all((gate > 0) & (gate < 1)))
        loss = -probs[:, 0].log().mean() + 0.25 * (
            torch.nn.functional.cross_entropy(seq, torch.zeros(4, dtype=torch.long))
            + torch.nn.functional.cross_entropy(desc, torch.zeros(4, dtype=torch.long)))
        loss.backward()
        for layer in (model.sequence.classifier[-1], model.descriptor, model.gate):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_gate_learns_sample_dependent_expert_weights(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, 400)
        seq = np.full((400, 9), 0.001)
        tree = np.full((400, 9), 0.001)
        choose_seq = np.arange(400) % 2 == 0
        for i in range(len(y)):
            good = seq if choose_seq[i] else tree
            bad = tree if choose_seq[i] else seq
            good[i, y[i]], good[i, 1 - y[i]] = 0.9, 0.093
            bad[i, y[i]], bad[i, 1 - y[i]] = 0.40, 0.593
        weights = fit_xgb_gate(seq, tree, y)
        prediction = apply_xgb_gate(seq, tree, weights)
        self.assertGreater((prediction.argmax(1) == y).mean(), 0.95)
        np.testing.assert_allclose(prediction.sum(1), 1.0, atol=1e-6)

    def test_v2_recipe_excludes_added_moe(self):
        rng = np.random.default_rng(2)
        models = list(run_v2.V2_MODELS)
        probs = [rng.dirichlet(np.ones(9), size=20) for _ in models]
        y = rng.integers(0, 9, 20)
        original = run_v2.make_recipes(models)["blend+bias"]
        extended = run_v2.make_recipes(models + ["moe_linear"])["v2:blend+bias"]
        old_params = original[0](probs, y)
        new_probs = probs + [rng.dirichlet(np.ones(9), size=20)]
        new_params = extended[0](new_probs, y)
        np.testing.assert_array_equal(original[1](probs, old_params),
                                      extended[1](new_probs, new_params))
        np.testing.assert_allclose(old_params["w"], new_params["w"])
        np.testing.assert_allclose(old_params["b"], new_params["b"])

    def test_stack_reports_both_moes_and_original_v2(self):
        rng = np.random.default_rng(7)
        models = list(run_v2.V2_MODELS) + ["moe_linear"]
        n_train, n_test = 45, 18
        y = np.tile(np.arange(9), 7)
        outer = np.repeat(np.arange(5), 9)
        config = {"data_sha256": "fixture"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "run"
            path.mkdir()
            np.savez(path / "folds.npz", train_idx=np.arange(n_train),
                     test_idx=np.arange(n_train, n_train + n_test), outer=outer,
                     y=y, groups=np.arange(len(y)).astype(str), ids=np.arange(len(y)))
            (path / "run_config.json").write_text(json.dumps(config))
            for name in models:
                oof = rng.dirichlet(np.ones(9), size=n_train)[None, :, :]
                inner = rng.dirichlet(np.ones(9), size=5 * n_train).reshape(1, 5, n_train, 9)
                test = rng.dirichlet(np.ones(9), size=n_test)[None, :, :]
                np.savez(path / ("base_" + name + ".npz"), oof=oof,
                         inner_oof=inner, test=test, config=json.dumps(config))
            args = SimpleNamespace(
                run_name="run", models=models, primary="v2:blend+bias",
                compare_recipes=["single:moe_linear", "moe:xgb_gate"], skip_test=False,
                recipes_only=True)
            with patch.object(run_v2, "OUT_ROOT", root), \
                    patch.object(run_v2, "E2_PREDICTIONS", str(path / "absent.csv")), \
                    patch.object(run_v2, "compare", return_value={
                        "delta_macro_f1": 0.0, "delta_ci95_low_group_bootstrap": 0.0,
                        "delta_ci95_high_group_bootstrap": 0.0,
                        "p_macro_f1_group_permutation": 1.0}):
                run_v2.stage_stack(args)
            result = next(path.glob("stack_*"))
            with (result / "test_metrics.csv").open() as fh:
                labels = {row["prediction"] for row in csv.DictReader(fh)}
            self.assertIn("primary: v2:blend+bias", labels)
            self.assertIn("exploratory: single:moe_linear", labels)
            self.assertIn("exploratory: moe:xgb_gate", labels)
            with (result / "nested_oof_recipes.csv").open() as fh:
                recipes = {row["recipe"] for row in csv.DictReader(fh)}
            self.assertEqual(recipes, {"v2:blend+bias", "single:xgb_hand",
                                       "single:moe_linear", "moe:xgb_gate"})
            self.assertTrue((path / "test_evaluations.log").exists())


if __name__ == "__main__":
    unittest.main()
