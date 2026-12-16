from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.brawl_model import BrawlMatch, build_model, predict_batch, read_training_data

TRAINING_HEADER = (
    "mode,map,team_1_brawler_1,team_1_brawler_2,team_1_brawler_3,"
    "team_2_brawler_1,team_2_brawler_2,team_2_brawler_3,team_1_win\n"
)


class BrawlModelTests(unittest.TestCase):
    def test_predict_batch_returns_probability(self) -> None:
        predictions, latency_ms = predict_batch(
            [
                BrawlMatch(
                    mode="brawlBall",
                    map="Sneaky Fields",
                    team_1_brawlers=("Shelly", "Colt", "Nita"),
                    team_2_brawlers=("El Primo", "Poco", "Rosa"),
                )
            ]
        )

        self.assertEqual(len(predictions), 1)
        self.assertIn(predictions[0].label, (0, 1))
        self.assertGreaterEqual(predictions[0].confidence, 0.0)
        self.assertLessEqual(predictions[0].confidence, 1.0)
        self.assertGreaterEqual(latency_ms, 0.0)

    def test_missing_training_data_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                build_model(missing_path)

    def test_training_data_rejects_empty_brawler_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text(
                TRAINING_HEADER
                + "brawlBall,Map,,Colt,Nita,El Primo,Poco,Rosa,1\n"
                + "gemGrab,Map,Shelly,Colt,Nita,El Primo,Poco,Rosa,0\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "empty category"):
                read_training_data(path)

    def test_training_data_requires_binary_labels_and_required_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text(
                TRAINING_HEADER
                + "brawlBall,Map,Shelly,Colt,Nita,El Primo,Poco,Rosa,2\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "label outside 0 and 1"):
                read_training_data(path)

            path.write_text("mode,map,team_1_win\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                read_training_data(path)


if __name__ == "__main__":
    unittest.main()
