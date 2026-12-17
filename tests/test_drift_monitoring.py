from __future__ import annotations

import csv
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.main import REQUEST_LOG_ENV, app
from scripts.benchmark import SAMPLE
from scripts.drift_smoke import NEW_MAP, drift, run_drift_smoke, send_phase
from src.brawl_model import unknown_category_counts

KNOWN = {
    "mode": SAMPLE.mode,
    "map": SAMPLE.map,
    "team_1_brawlers": list(SAMPLE.team_1_brawlers),
    "team_2_brawlers": list(SAMPLE.team_2_brawlers),
}
UNKNOWN = {
    **KNOWN,
    "map": "Carte inexistante",
    "team_1_brawlers": ["Brawler inexistant", *SAMPLE.team_1_brawlers[1:]],
}


class UnknownCategoryTests(unittest.TestCase):
    def test_known_match_has_no_unknown_category(self) -> None:
        self.assertEqual(unknown_category_counts([SAMPLE]), (0, 0))

    def test_unknown_map_and_brawler_are_counted(self) -> None:
        drifted = replace(
            SAMPLE,
            map="Carte inexistante",
            team_1_brawlers=("Brawler inexistant", "Colt", "Nita"),
        )

        self.assertEqual(unknown_category_counts([SAMPLE, drifted]), (2, 1))

    def test_brawler_case_is_normalised_like_training(self) -> None:
        shouted = replace(SAMPLE, team_2_brawlers=("EL PRIMO", "POCO", "ROSA"))

        self.assertEqual(unknown_category_counts([shouted]), (0, 0))


class DriftMetricsApiTests(unittest.TestCase):
    def test_metrics_expose_unknown_category_rate(self) -> None:
        client = TestClient(app)
        before = client.get("/metrics").json()

        response = client.post("/predict", json={"instances": [KNOWN, UNKNOWN]})
        after = client.get("/metrics").json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            after["categorical_values_total"] - before["categorical_values_total"], 16
        )
        self.assertEqual(
            after["unknown_categories_total"] - before["unknown_categories_total"], 2
        )
        self.assertEqual(
            after["instances_with_unknown_total"] - before["instances_with_unknown_total"], 1
        )
        self.assertGreater(after["unknown_category_rate"], 0.0)

    def test_request_log_records_successes_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "requests.csv"
            with patch.dict(os.environ, {REQUEST_LOG_ENV: str(log_path)}):
                client = TestClient(app)
                client.post("/predict", json={"instances": [KNOWN, UNKNOWN]})
                client.post("/predict", json={"instances": []})
                client.get("/metrics")

            with log_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual([row["status"] for row in rows], ["200", "422"])
        self.assertEqual(rows[0]["batch_size"], "2")
        self.assertEqual(rows[0]["unknown_categories"], "2")
        self.assertGreater(float(rows[0]["server_ms"]), 0.0)
        self.assertGreater(float(rows[0]["model_latency_ms"]), 0.0)
        self.assertEqual(rows[1]["batch_size"], "")

    def test_request_log_is_disabled_without_environment_variable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(REQUEST_LOG_ENV, None)
                TestClient(app).post("/predict", json={"instances": [KNOWN]})
            self.assertEqual(list(Path(directory).iterdir()), [])


def _metrics(values: int, unknown: int, affected: int) -> Mock:
    response = Mock()
    response.json.return_value = {
        "categorical_values_total": values,
        "unknown_categories_total": unknown,
        "instances_with_unknown_total": affected,
    }
    return response


class DriftSmokeTests(unittest.TestCase):
    def test_drift_is_deterministic_and_does_not_mutate_input(self) -> None:
        matches = [dict(KNOWN, team_1_brawlers=list(KNOWN["team_1_brawlers"])) for _ in range(200)]

        first = drift(matches, brawler_share=0.5, map_share=0.5, seed=1)
        second = drift(matches, brawler_share=0.5, map_share=0.5, seed=1)

        self.assertEqual(first, second)
        self.assertTrue(any(match["map"] == NEW_MAP for match in first))
        self.assertTrue(all(match["map"] == SAMPLE.map for match in matches))

    @patch("scripts.drift_smoke.requests.post")
    @patch("scripts.drift_smoke.requests.get")
    def test_send_phase_computes_rate_from_metric_deltas(self, get: Mock, post: Mock) -> None:
        get.side_effect = [_metrics(100, 0, 0), _metrics(180, 8, 6)]
        post.return_value.status_code = 200

        result = send_phase("http://example.test", [KNOWN] * 10, batch_size=5)

        self.assertEqual(post.call_count, 2)
        self.assertEqual(result["unknown_category_rate"], 0.1)
        self.assertEqual(result["instances_with_unknown_share"], 0.6)
        self.assertTrue(result["alert_triggered"])

    @patch("scripts.drift_smoke.holdout_matches", return_value=[(KNOWN, 1)] * 20)
    @patch("scripts.drift_smoke.requests.post")
    @patch("scripts.drift_smoke.requests.get")
    def test_missing_alert_on_drift_fails_the_scenario(
        self, get: Mock, post: Mock, _matches: Mock
    ) -> None:
        get.side_effect = [_metrics(0, 0, 0), _metrics(160, 0, 0)] * 2
        post.return_value.status_code = 200

        with self.assertRaisesRegex(RuntimeError, "ne s'est pas déclenchée"):
            run_drift_smoke("http://example.test", Path("unused.csv"), instances=20)


if __name__ == "__main__":
    unittest.main()
