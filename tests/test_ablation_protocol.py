from types import SimpleNamespace
from pathlib import Path
import csv
import tempfile
import unittest

import torch

from experiments.ablation.ablation_models import VARIANT_REGISTRY
from experiments.ablation.run_ablation import ABLATION_VARIANTS
from loaddata import GraphSample
from train import (
    centered_linear_cka,
    compute_egi_representation_metrics,
    equivalent_gate_representation_distance,
    save_ablation_run,
)


class IdentityEmbeddingModel(torch.nn.Module):
    def forward(self, node_features, edge_index_s):
        return node_features, node_features.new_zeros((node_features.size(0), 1))


class AblationModelTests(unittest.TestCase):
    def _args(self, task_type="eq"):
        return SimpleNamespace(
            task_type=task_type,
            use_backward=-1,
            use_layer_moe=1,
            dropout=0.0,
        )

    def test_all_registered_variants_forward(self):
        x = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        edges = torch.tensor([[0, 1, 1], [1, 2, -1]], dtype=torch.long)
        for name, model_cls in VARIANT_REGISTRY.items():
            with self.subTest(variant=name):
                model = model_cls(
                    args=self._args("eq"),
                    node_num=3,
                    device=torch.device("cpu"),
                    in_dim=3,
                    out_dim=8,
                    layer_num=2,
                    dropout=0.0,
                )
                embedding, probability = model(x, edges)
                self.assertEqual(tuple(embedding.shape), (3, 8))
                self.assertEqual(tuple(probability.shape), (3, 1))
                self.assertTrue(torch.isfinite(embedding).all())
                self.assertTrue(torch.isfinite(probability).all())

    def test_batch_protocol_has_exactly_five_shared_ablations(self):
        self.assertEqual(
            ABLATION_VARIANTS,
            [
                "no_signed_phase_transition",
                "no_dual_phase_state",
                "no_graph_context_norm",
                "no_gated_residual",
                "no_adaptive_hierarchical_fusion",
            ],
        )
        self.assertNotIn("full", ABLATION_VARIANTS)
        self.assertNotIn("no_logic_aware_readout", VARIANT_REGISTRY)

    def test_centered_linear_cka_identity(self):
        representation = torch.tensor(
            [[1.0, 2.0], [2.0, 0.0], [4.0, 3.0], [0.0, 1.0]]
        )
        self.assertAlmostEqual(
            centered_linear_cka(representation, representation), 1.0, places=12
        )

    def test_egrd_is_zero_for_scale_equivalent_representations(self):
        left = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        egrd, pair_std = equivalent_gate_representation_distance(left, 3.0 * left)
        self.assertAlmostEqual(egrd, 0.0, places=12)
        self.assertAlmostEqual(pair_std, 0.0, places=12)

    def test_egi_cka_uses_only_strict_pairs(self):
        sample = GraphSample(
            graph_name="g0",
            graph_dir=Path("g0"),
            edge_index_s=torch.tensor([[0, 1, 1]], dtype=torch.long),
            pair_index=torch.tensor([[0, 1, 0, 2], [1, 2, 2, 0]], dtype=torch.long),
            node_features=torch.tensor(
                [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            ),
            node_labels=torch.zeros(3),
            tt_dis=torch.tensor([0.0, 0.25, 0.0, 0.0]),
            eq_sim=torch.tensor([1.0, 0.75, 1.0, 1.0]),
        )
        metrics, manifest = compute_egi_representation_metrics(IdentityEmbeddingModel(), [sample])
        self.assertTrue(torch.isfinite(torch.tensor(metrics["cka"])))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["egrd"])))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["egrd_pair_std"])))
        self.assertEqual(len(manifest), 3)
        self.assertEqual([(row["node_a"], row["node_b"]) for row in manifest], [(0, 1), (0, 2), (2, 0)])

    def test_spp_raw_schema_excludes_cka(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spp.csv"
            save_ablation_run(
                path,
                {
                    "variant": "full",
                    "seed": 0,
                    "mae": 0.1,
                    "rmse": 0.2,
                    "best_epoch": 1,
                    "epochs_trained": 1,
                    "trainable_params": 10,
                    "avg_train_time_per_epoch": 0.3,
                    "total_train_time": 0.3,
                    "checkpoint_path": "checkpoint.pth",
                },
                "spp",
            )
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                fieldnames = csv.DictReader(handle).fieldnames
            self.assertNotIn("cka", fieldnames)
            self.assertNotIn("egrd", fieldnames)

    def test_egi_raw_schema_contains_both_representation_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "egi.csv"
            save_ablation_run(
                path,
                {
                    "variant": "full",
                    "seed": 0,
                    "mae": 0.1,
                    "rmse": 0.2,
                    "cka": 0.9,
                    "egrd": 0.05,
                    "egrd_pair_std": 0.01,
                    "representation_pair_count": 3,
                    "best_epoch": 1,
                    "epochs_trained": 1,
                    "trainable_params": 10,
                    "avg_train_time_per_epoch": 0.3,
                    "total_train_time": 0.3,
                    "checkpoint_path": "checkpoint.pth",
                },
                "egi",
            )
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                fieldnames = csv.DictReader(handle).fieldnames
            self.assertIn("cka", fieldnames)
            self.assertIn("egrd", fieldnames)


if __name__ == "__main__":
    unittest.main()
