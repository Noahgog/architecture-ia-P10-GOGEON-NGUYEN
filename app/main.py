from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.brawl_model import BrawlMatch, get_model, predict_batch

app = FastAPI(
    title="P10 IA as a Service",
    version="0.1.0",
    description="API de prédiction du vainqueur d'un match Brawl Stars.",
)
app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).parent / "static"),
    name="static",
)


class PredictionRequest(BaseModel):
    instances: list[BrawlMatch] = Field(..., min_length=1)


class PredictionItem(BaseModel):
    label: int
    confidence: float


class PredictionResponse(BaseModel):
    predictions: list[PredictionItem]
    model_latency_ms: float


class MetricsResponse(BaseModel):
    prediction_requests_total: int
    prediction_errors_total: int
    model_latency_total_ms: float
    model_latency_average_ms: float
    model_latency_p50_ms: float
    model_latency_p95_ms: float
    model_latency_p99_ms: float
    model_latency_samples: int


_metrics_lock = Lock()
_LATENCY_WINDOW_SIZE = 1000
_prediction_requests_total = 0
_prediction_errors_total = 0
_model_latency_total_ms = 0.0
_model_latency_samples: deque[float] = deque(maxlen=_LATENCY_WINDOW_SIZE)

_HOME_PAGE = """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prédiction Brawl Stars</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; background: #10131d; color: #f5f6fa; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px; box-sizing: border-box; background: linear-gradient(120deg, #10131d99, #10131d88), url("/static/arena-background.svg") center / cover fixed; }
    main { width: min(100%, 820px); background: #1b2030e8; border: 1px solid #ffffff30; border-radius: 20px; padding: clamp(22px, 5vw, 40px); box-sizing: border-box; box-shadow: 0 24px 80px #0008; backdrop-filter: blur(8px); }
    h1 { margin: 0 0 8px; font-size: clamp(1.7rem, 5vw, 2.4rem); }
    p { color: #b7bfd3; line-height: 1.55; }
    form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 24px; margin-top: 24px; }
    label { display: grid; gap: 7px; color: #d7dced; font-size: .92rem; }
    input, select { min-width: 0; border: 1px solid #454e68; border-radius: 10px; padding: 12px; color: #fff; background: #111522; font: inherit; }
    #mode-select, #map-select { min-height: 58px; padding: 16px; font-size: 1.08rem; }
    input:focus, select:focus { outline: 2px solid #8a7dff; border-color: transparent; }
    button { grid-column: 1 / -1; border: 0; border-radius: 10px; padding: 14px; color: #10131d; background: #a99dff; font: inherit; font-weight: 750; cursor: pointer; }
    button:disabled { opacity: .65; cursor: wait; }
    #result { margin-top: 22px; padding: 16px; border-radius: 12px; background: #111522; }
    #result[hidden] { display: none; }
    #prediction { margin: 0; color: #fff; font-size: 1.2rem; font-weight: 700; }
    #details { margin: 6px 0 0; font-size: .92rem; }
    .hint { margin-top: 22px; font-size: .85rem; }
    a { color: #b8adff; }
    @media (max-width: 480px) { form { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <h1>Prédicteur Brawl Stars</h1>
    <p>Renseigne les moyennes des deux équipes pour obtenir une prédiction issue du modèle.</p>
    <form id="prediction-form">
      <label>Mode
        <select id="mode-select" name="mode" required>
          <option value="brawlBall">Brawl Ball</option>
          <option value="gemGrab">Gem Grab</option>
          <option value="heist">Braquage</option>
          <option value="hotZone">Zone réservée</option>
          <option value="knockout">K.-O.</option>
          <option value="bounty">Prime</option>
        </select>
      </label>
      <label>Carte
        <select id="map-select" name="map" required></select>
      </label>
      <label>Elo moyen — équipe 1<input name="team_1_avg_elo" type="number" step="any" value="12.5" required></label>
      <label>Elo moyen — équipe 2<input name="team_2_avg_elo" type="number" step="any" value="11" required></label>
      <label>Pouvoir moyen — équipe 1<input name="team_1_avg_power" type="number" step="any" value="11" required></label>
      <label>Pouvoir moyen — équipe 2<input name="team_2_avg_power" type="number" step="any" value="11" required></label>
      <button id="submit-button" type="submit">Prédire le vainqueur</button>
    </form>
    <section id="result" aria-live="polite" hidden>
      <p id="prediction"></p>
      <p id="details"></p>
    </section>
    <p class="hint">API interactive : <a href="/docs">ouvrir la documentation Swagger</a></p>
  </main>
  <script>
    const form = document.querySelector("#prediction-form");
    const button = document.querySelector("#submit-button");
    const result = document.querySelector("#result");
    const prediction = document.querySelector("#prediction");
    const details = document.querySelector("#details");
    const modeSelect = document.querySelector("#mode-select");
    const mapSelect = document.querySelector("#map-select");
    const mapsByMode = {
      brawlBall: ["Sneaky Fields"],
      gemGrab: ["Gem Fort"],
      heist: ["Kaboom Canyon"],
      hotZone: ["Dueling Beetles"],
      knockout: ["New Horizons"],
      bounty: ["Dry Season"]
    };

    function updateMaps() {
      mapSelect.replaceChildren(...mapsByMode[modeSelect.value].map((map) => {
        const option = document.createElement("option");
        option.value = map;
        option.textContent = map;
        return option;
      }));
    }

    modeSelect.addEventListener("change", updateMaps);
    updateMaps();

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      button.textContent = "Calcul en cours…";
      result.hidden = false;
      prediction.textContent = "Le modèle analyse le match…";
      details.textContent = "";

      const values = new FormData(form);
      const instance = {
        mode: values.get("mode"),
        map: values.get("map"),
        team_1_avg_elo: Number(values.get("team_1_avg_elo")),
        team_2_avg_elo: Number(values.get("team_2_avg_elo")),
        team_1_avg_power: Number(values.get("team_1_avg_power")),
        team_2_avg_power: Number(values.get("team_2_avg_power"))
      };

      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ instances: [instance] })
        });
        const body = await response.json();
        if (!response.ok) {
          const message = typeof body.detail === "string" ? body.detail : "Vérifie les champs du match.";
          throw new Error(message);
        }
        const predictionItem = body.predictions[0];
        const winningTeam = predictionItem.label === 1 ? 1 : 2;
        prediction.textContent = `Équipe ${winningTeam} favorite`;
        details.textContent = `Confiance : ${(predictionItem.confidence * 100).toFixed(1)} % · Latence modèle : ${body.model_latency_ms.toFixed(2)} ms`;
      } catch (error) {
        prediction.textContent = "La prédiction a échoué.";
        details.textContent = error.message;
      } finally {
        button.disabled = false;
        button.textContent = "Prédire le vainqueur";
      }
    });
  </script>
</body>
</html>"""


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] + (
        ordered[upper_index] - ordered[lower_index]
    ) * fraction


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    return HTMLResponse(_HOME_PAGE)


@app.get("/health/ready")
def readiness() -> dict[str, str]:
    try:
        get_model()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ready"}


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    with _metrics_lock:
        requests_total = _prediction_requests_total
        errors_total = _prediction_errors_total
        latency_total_ms = _model_latency_total_ms
        latency_samples = list(_model_latency_samples)

    successful_requests = requests_total - errors_total
    average_latency_ms = (
        latency_total_ms / successful_requests if successful_requests else 0.0
    )
    return MetricsResponse(
        prediction_requests_total=requests_total,
        prediction_errors_total=errors_total,
        model_latency_total_ms=latency_total_ms,
        model_latency_average_ms=average_latency_ms,
        model_latency_p50_ms=_percentile(latency_samples, 0.50),
        model_latency_p95_ms=_percentile(latency_samples, 0.95),
        model_latency_p99_ms=_percentile(latency_samples, 0.99),
        model_latency_samples=len(latency_samples),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    global _prediction_requests_total, _prediction_errors_total
    global _model_latency_total_ms

    with _metrics_lock:
        _prediction_requests_total += 1

    try:
        predictions, model_latency_ms = predict_batch(
            [
                BrawlMatch(
                    mode=item.mode,
                    map=item.map,
                    team_1_avg_elo=item.team_1_avg_elo,
                    team_2_avg_elo=item.team_2_avg_elo,
                    team_1_avg_power=item.team_1_avg_power,
                    team_2_avg_power=item.team_2_avg_power,
                )
                for item in request.instances
            ]
        )
    except FileNotFoundError as error:
        with _metrics_lock:
            _prediction_errors_total += 1
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        with _metrics_lock:
            _prediction_errors_total += 1
        raise HTTPException(status_code=422, detail=str(error)) from error

    with _metrics_lock:
        _model_latency_total_ms += model_latency_ms
        _model_latency_samples.append(model_latency_ms)

    return PredictionResponse(
        predictions=[
            PredictionItem(label=item.label, confidence=item.confidence)
            for item in predictions
        ],
        model_latency_ms=model_latency_ms,
    )
