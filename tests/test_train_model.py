from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.train_model import train_artifact
from src.brawl_model import load_model, metadata_path_for

HEADER = (
    "mode,map,team_1_brawler_1,team_1_brawler_2,team_1_brawler_3,"
    "team_2_brawler_1,team_2_brawler_2,team_2_brawler_3,team_1_win"
)


def write_training_csv(path: Path) -> None:
    rows = [HEADER]
    for label in (0, 1):
        for index in range(10):
            rows.append(
                f"mode{index % 2},map{index % 3},team{label},brawler{index % 3},"
                f"pick{index % 4},opponent{label},support{index % 2},"
                f"counter{index % 5},{label}"
            )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class TrainModelTests(unittest.TestCase):
    def test_artifact_round_trip_matches_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "matches.csv"
            model_path = Path(directory) / "model.joblib"
            write_training_csv(data_path)

            metadata = train_artifact(data_path, model_path, test_size=0.3, random_state=7)
            model, info = load_model(model_path, data_path, prefer_data=False)

            self.assertEqual(info.source, "artifact")
            self.assertEqual(info.artifact_sha256, metadata["artifact_sha256"])
            self.assertEqual(info.data_sha256, metadata["data_sha256"])
            self.assertEqual(info.training_rows, 14)
            self.assertFalse(info.representative)
            self.assertEqual(info.artifact_size_bytes, model_path.stat().st_size)
            self.assertEqual(metadata["test_samples"], 6)
            self.assertIn("balanced_accuracy", metadata["holdout_quality"])
            self.assertEqual(
                json.loads(metadata_path_for(model_path).read_text(encoding="utf-8")),
                metadata,
            )
            self.assertEqual(model.predict_proba([["mode0"] * 8]).shape, (1, 2))

    def test_tampered_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "matches.csv"
            model_path = Path(directory) / "model.joblib"
            write_training_csv(data_path)
            train_artifact(data_path, model_path, test_size=0.3, random_state=7)
            model_path.write_bytes(model_path.read_bytes() + b"tampered")

            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_model(model_path, data_path, prefer_data=False)

    def test_explicit_data_path_retrains_instead_of_loading_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "matches.csv"
            write_training_csv(data_path)

            _, info = load_model(
                Path(directory) / "absent.joblib", data_path, prefer_data=True
            )

            self.assertEqual(info.source, "trained_at_startup")
            self.assertEqual(info.training_rows, 20)
            self.assertIsNone(info.artifact_sha256)


if __name__ == "__main__":
    unittest.main()
