from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.main import app


class HomePageTests(unittest.TestCase):
    def test_home_page_contains_match_form_and_prediction_action(self) -> None:
        client = TestClient(app)
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Prédicteur Brawl Stars", response.text)
        self.assertIn('url("/static/arena-background.svg")', response.text)
        self.assertIn('id="prediction-form"', response.text)
        self.assertIn('<select id="mode-select" name="mode" required>', response.text)
        self.assertIn('<select id="map-select" name="map" required>', response.text)
        self.assertIn('brawlBall: ["Sneaky Fields"]', response.text)
        self.assertIn('gemGrab: ["Gem Fort"]', response.text)
        self.assertIn('modeSelect.addEventListener("change", updateMaps)', response.text)
        self.assertIn('fetch("/predict"', response.text)
        self.assertIn("predictionItem.label === 1 ? 1 : 2", response.text)
        self.assertIn('href="/docs"', response.text)

        background = client.get("/static/arena-background.svg")
        self.assertEqual(background.status_code, 200)
        self.assertIn("image/svg+xml", background.headers["content-type"])
        self.assertIn("<svg", background.text)


if __name__ == "__main__":
    unittest.main()
