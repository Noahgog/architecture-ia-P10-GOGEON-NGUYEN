from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.compare_models import compare_model


class ModelComparisonTests(unittest.TestCase):
    def test_comparison_reports_quality_latency_size_and_peak_memory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "matches.csv"
            rows = [
                "mode,map,team_1_brawler_1,team_1_brawler_2,"
                "team_1_brawler_3,team_2_brawler_1,team_2_brawler_2,"
                "team_2_brawler_3,team_1_win"
            ]
            for label in (0, 1):
                for index in range(10):
                    rows.append(
                        f"mode{index % 2},map{index % 3},"
                        f"team{label},brawler{index % 3},pick{index % 4},"
                        f"opponent{label},support{index % 2},"
                        f"counter{index % 5},{label}"
                    )
            data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

            result = compare_model(
                "logistic",
                data_path,
                test_size=0.3,
                random_state=7,
                warmup_repetitions=1,
                timed_repetitions=30,
            )

        self.assertEqual(result["train_samples"], 14)
        self.assertEqual(result["test_samples"], 6)
        self.assertGreater(result["serialized_pickle_size_bytes"], 0)
        self.assertGreater(result["process_peak_rss_mib"], 0)
        self.assertIn("accuracy", result["quality"])
        self.assertEqual(result["single_match_inference"]["timed_repetitions"], 30)
        self.assertGreater(result["single_match_inference"]["p95_ms"], 0)

    def test_comparison_rejects_too_few_timed_repetitions(self) -> None:
        with self.assertRaisesRegex(ValueError, "au moins 30"):
            compare_model("logistic", timed_repetitions=29)


if __name__ == "__main__":
    unittest.main()
