from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts.prepare_brawl_data import (
    DEFAULT_DATASET_REVISION,
    OUTPUT_COLUMNS,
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
