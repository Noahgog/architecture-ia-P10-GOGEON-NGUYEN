from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_model import evaluate_model


class EvaluateModelTests(unittest.TestCase):
    def test_evaluation_is_reproducible_and_returns_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "matches.csv"
            rows = [
                "mode,map,team_1_avg_elo,team_2_avg_elo,"
                "team_1_avg_power,team_2_avg_power,team_1_win"
            ]
            for label in (0, 1):
                for index in range(10):
                    team_1_elo = 10 + label * 10
                    team_2_elo = 20 - label * 10
                    rows.append(
                        f"mode{index % 2},map{index % 3},{team_1_elo},"
                        f"{team_2_elo},"
                        f"11,11,{label}"
                    )
            data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

            first = evaluate_model(data_path, test_size=0.25, random_state=7)
            second = evaluate_model(data_path, test_size=0.25, random_state=7)

        self.assertEqual(first, second)
        self.assertEqual(first["train_samples"], 15)
        self.assertEqual(first["test_samples"], 5)
        self.assertEqual(first["class_counts"], {"0": 10, "1": 10})
        self.assertIn("metrics", first["elo_baseline"])
        self.assertIn("strictly higher", first["elo_baseline"]["rule"])
        self.assertEqual(
            set(first["metrics"]),
            {
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "confusion_matrix",
            },
        )
        self.assertEqual(sum(map(sum, first["metrics"]["confusion_matrix"])), 5)
        self.assertEqual(
            first["elo_baseline"]["metrics"]["accuracy"],
            1.0,
        )
        self.assertEqual(
            first["random_forest"]["configuration"]["n_estimators"],
            200,
        )
        self.assertEqual(
            first["random_forest"]["metrics"]["accuracy"],
            1.0,
        )
        self.assertEqual(
            first["model_minus_elo_baseline"]["accuracy"],
            first["metrics"]["accuracy"]
            - first["elo_baseline"]["metrics"]["accuracy"],
        )
        self.assertEqual(
            first["random_forest_minus_logistic_regression"]["accuracy"],
            first["random_forest"]["metrics"]["accuracy"]
            - first["metrics"]["accuracy"],
        )

    def test_evaluation_rejects_invalid_test_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "test-size"):
            evaluate_model(test_size=1.0)


if __name__ == "__main__":
    unittest.main()
