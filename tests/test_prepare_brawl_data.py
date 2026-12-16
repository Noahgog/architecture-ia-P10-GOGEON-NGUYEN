from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.prepare_brawl_data import (
    DEFAULT_DATASET_REVISION,
    OUTPUT_COLUMNS,
    main,
    parse_args,
    prepare_row,
    team_1_won,
)


class PrepareBrawlDataTests(unittest.TestCase):
    def test_defaults_pin_data_revision_and_keep_output_out_of_source_data(self) -> None:
        with patch("sys.argv", ["prepare_brawl_data"]):
            args = parse_args()

        self.assertEqual(args.revision, DEFAULT_DATASET_REVISION)
        self.assertEqual(args.output, "results/brawlstars_ranked_prepared.csv")
        self.assertEqual(args.shuffle_buffer_size, 0)
        self.assertEqual(args.seed, 42)

    @patch("scripts.prepare_brawl_data.load_dataset")
    def test_seeded_shuffle_and_manifest_are_reproducible(
        self,
        load_dataset: Mock,
    ) -> None:
        source = {
            "mode": "brawlBall",
            "map": "Sneaky Fields",
            "record": "T1-T2-T1",
            **{
                f"t{team}_b{slot}_name": f"team{team}-brawler{slot}"
                for team in (1, 2)
                for slot in range(3)
            },
        }
        loss_source = {
            **source,
            "record": "T2-T1-T2",
        }
        dataset = Mock()
        dataset.shuffle.return_value = [source, loss_source]
        load_dataset.return_value = dataset

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample.csv"
            metadata = Path(directory) / "sample.json"
            arguments = [
                "prepare_brawl_data",
                "--limit",
                "2",
                "--output",
                str(output),
                "--shuffle-buffer-size",
                "10000",
                "--seed",
                "42",
                "--metadata-output",
                str(metadata),
            ]
            with patch("sys.argv", arguments):
                main()

            dataset.shuffle.assert_called_once_with(seed=42, buffer_size=10000)
            manifest = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual(manifest["valid_rows_written"], 2)
            self.assertEqual(manifest["invalid_rows_skipped"], 0)
            self.assertEqual(manifest["shuffle_buffer_size"], 10000)
            self.assertEqual(manifest["seed"], 42)
            self.assertEqual(manifest["label_counts"], {"0": 1, "1": 1})
            self.assertEqual(
                manifest["output_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )

    def test_set_result_counts_round_wins_and_ignores_ties(self) -> None:
        self.assertEqual(team_1_won("T1-T2-T1"), 1)
        self.assertEqual(team_1_won("T2-T1-T2"), 0)
        self.assertIsNone(team_1_won("T1-T2"))
        self.assertIsNone(team_1_won("T1-NA"))

    def test_prepare_row_preserves_each_team_brawler(self) -> None:
        source = {
            "mode": "brawlBall",
            "map": "Sneaky Fields",
            "record": "T1-T2-T1",
            **{
                f"t{team}_b{slot}_name": f"team{team}-brawler{slot}"
                for team in (1, 2)
                for slot in range(3)
            },
        }

        row = prepare_row(source)

        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(set(row), set(OUTPUT_COLUMNS))
        self.assertEqual(row["team_1_brawler_1"], "team1-brawler0")
        self.assertEqual(row["team_2_brawler_3"], "team2-brawler2")
        self.assertEqual(row["team_1_win"], 1)

    def test_prepare_row_skips_incomplete_picks(self) -> None:
        source = {
            "mode": "brawlBall",
            "map": "Sneaky Fields",
            "record": "T1-T2-T1",
            **{
                f"t{team}_b{slot}_name": f"brawler{team}{slot}"
                for team in (1, 2)
                for slot in range(3)
            },
        }
        source["t2_b1_name"] = ""

        self.assertIsNone(prepare_row(source))


if __name__ == "__main__":
    unittest.main()
