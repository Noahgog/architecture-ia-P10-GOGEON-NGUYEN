from __future__ import annotations

import re
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.brawl_model import Prediction
from app.main import app


class HomePageTests(unittest.TestCase):
    def test_home_page_contains_match_form_and_prediction_action(self) -> None:
        client = TestClient(app)
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Brawlédiction", response.text)
        self.assertIn('url("/static/arena-background.svg")', response.text)
        self.assertIn('id="prediction-form"', response.text)
        self.assertIn('<select id="mode-select" name="mode" required>', response.text)
        self.assertIn('<select id="map-select" name="map" required>', response.text)
        self.assertIn("const mapsByMode = {", response.text)
        self.assertIn('modeSelect.addEventListener("change", updateMapOptions)', response.text)
        map_groups = re.search(r"const mapsByMode = \{(.*?)\n    \};", response.text, re.DOTALL)
        self.assertIsNotNone(map_groups)
        assert map_groups is not None
        groups = re.findall(r'\w+: \[([^\]]+)\]', map_groups.group(1))
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(len(re.findall(r'"[^"]+"', group)) == 4 for group in groups))
        self.assertIn("team-${team}-score-${slot}", response.text)
        self.assertIn("scores.reduce((sum, score) => sum + score, 0) / scores.length", response.text)
        self.assertIn("rankBadgeBaseUrl", response.text)
        self.assertIn("Moyenne Ranked de l’équipe", response.text)
        self.assertIn("à titre indicatif et ne participe pas à la prédiction", response.text)
        self.assertIn('select.required = true', response.text)
        self.assertIn('fetch("/static/brawlers.json")', response.text)
        self.assertIn("brawlify.com", response.text)
        self.assertIn("Choisis :", response.text)
        self.assertIn("<li>Le mode</li>", response.text)
        self.assertIn("<li>La carte</li>", response.text)
        self.assertIn("<li>Les 6 brawlers</li>", response.text)
        self.assertIn("Le score moyen en ranked", response.text)
        self.assertNotIn("le jeu de données ne contient pas le rang de compte", response.text.lower())
        self.assertIn("Confiance du modèle", response.text)
        self.assertIn('role="progressbar"', response.text)
        self.assertIn('fetch("/predict"', response.text)
        self.assertIn("predictionItem.label === 1 ? 1 : 2", response.text)
        self.assertIn('href="/docs"', response.text)

        catalogue = client.get("/static/brawlers.json")
        self.assertEqual(catalogue.status_code, 200)
        self.assertGreaterEqual(len(catalogue.json()["brawlers"]), 6)

        background = client.get("/static/arena-background.svg")
        self.assertEqual(background.status_code, 200)
        self.assertIn("image/svg+xml", background.headers["content-type"])
        self.assertIn("<svg", background.text)

    def test_predict_passes_six_brawlers_to_model(self) -> None:
        client = TestClient(app)
        match = {
            "mode": "brawlBall",
            "map": "Sneaky Fields",
            "team_1_brawlers": ["shelly", "colt", "nita"],
            "team_2_brawlers": ["el primo", "poco", "rosa"],
        }
        with patch(
            "app.main.predict_batch",
            return_value=([Prediction(label=1, confidence=0.75)], 1.25),
        ) as predict_batch:
            response = client.post("/predict", json={"instances": [match]})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predictions"][0]["label"], 1)
        self.assertGreaterEqual(float(response.headers["x-server-time-ms"]), 0.0)
        self.assertEqual(
            predict_batch.call_args.args[0][0].team_1_brawlers,
            ("shelly", "colt", "nita"),
        )
        self.assertEqual(
            predict_batch.call_args.args[0][0].team_2_brawlers,
            ("el primo", "poco", "rosa"),
        )

    def test_model_info_exposes_served_model_provenance(self) -> None:
        client = TestClient(app)
        response = client.get("/model/info")

        self.assertEqual(response.status_code, 200)
        info = response.json()
        self.assertIn(info["source"], ("artifact", "trained_at_startup"))
        self.assertEqual(len(info["data_sha256"]), 64)
        self.assertGreater(info["encoded_feature_count"], 0)
        ready = client.get("/health/ready").json()
        self.assertEqual(ready["model_source"], info["source"])

    def test_predict_rejects_incomplete_teams(self) -> None:
        client = TestClient(app)
        with patch("app.main._prediction_requests_total", 0), patch(
            "app.main._prediction_errors_total", 0
        ):
            response = client.post(
                "/predict",
                json={
                    "instances": [
                        {
                            "mode": "brawlBall",
                            "map": "Sneaky Fields",
                            "team_1_brawlers": ["shelly", "colt"],
                            "team_2_brawlers": ["el primo", "poco", "rosa"],
                        }
                    ]
                },
            )
            metrics = client.get("/metrics").json()

        self.assertEqual(response.status_code, 422)
        self.assertEqual(metrics["prediction_requests_total"], 1)
        self.assertEqual(metrics["prediction_errors_total"], 1)


if __name__ == "__main__":
    unittest.main()
