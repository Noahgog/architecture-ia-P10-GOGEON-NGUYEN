from __future__ import annotations

import csv
import math
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.brawl_model import (
    BrawlMatch,
    get_model_info,
    predict_batch,
    unknown_category_counts,
)

SERVER_TIME_HEADER = "x-server-time-ms"
REQUEST_LOG_ENV = "BRAWL_REQUEST_LOG"
REQUEST_LOG_FIELDS = (
    "timestamp_utc",
    "pid",
    "status",
    "batch_size",
    "model_latency_ms",
    "server_ms",
    "unknown_categories",
)
_request_log_lock = Lock()


def write_request_log(row: dict[str, object]) -> None:
    """Ajoute une ligne au journal CSV si ``BRAWL_REQUEST_LOG`` est défini.

    Le fichier est ouvert en ajout ; l'en-tête est écrit s'il est vide. Avec
    plusieurs workers, chaque ligne porte le PID du worker qui l'a écrite.
    """
    path = os.environ.get(REQUEST_LOG_ENV)
    if not path:
        return
    with _request_log_lock, open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REQUEST_LOG_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in REQUEST_LOG_FIELDS})


class ServerTimingMiddleware:
    """Ajoute le temps passé dans l'application ASGI à chaque réponse.

    Le chronomètre démarre quand Uvicorn transmet la requête à l'application
    et s'arrête à l'envoi des en-têtes de réponse : il couvre la lecture du
    corps, la validation Pydantic, le passage au thread pool, l'inférence et
    la sérialisation JSON, mais pas le parsing HTTP d'Uvicorn ni le réseau.
    Le benchmark s'en sert pour décomposer l'overhead du service.

    Pour ``POST /predict``, il écrit aussi le journal par requête (voir
    ``write_request_log``) une fois la réponse entièrement envoyée.
    """

    def __init__(self, app: object) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        response: dict[str, object] = {}

        async def send_with_timing(message) -> None:  # type: ignore[no-untyped-def]
            if message["type"] == "http.response.start":
                elapsed_ms = (perf_counter() - started) * 1000
                response.update(status=message["status"], server_ms=round(elapsed_ms, 4))
                headers = [
                    *message.get("headers", []),
                    (SERVER_TIME_HEADER.encode(), f"{elapsed_ms:.4f}".encode()),
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_timing)

        if scope.get("method") == "POST" and scope.get("path") == "/predict":
            details = scope.get("state", {}).get("prediction_log", {})
            write_request_log(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "pid": os.getpid(),
                    **response,
                    **details,
                }
            )


app = FastAPI(
    title="P10 IA as a Service",
    version="0.2.0",
    description="API de prédiction du vainqueur d'un match Brawl Stars.",
)
app.add_middleware(ServerTimingMiddleware)
app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).parent / "static"),
    name="static",
)


BrawlerName = Annotated[str, Field(min_length=1, max_length=64)]


class PredictionMatch(BaseModel):
    mode: str = Field(..., min_length=1, max_length=64)
    map: str = Field(..., min_length=1, max_length=128)
    team_1_brawlers: tuple[BrawlerName, BrawlerName, BrawlerName]
    team_2_brawlers: tuple[BrawlerName, BrawlerName, BrawlerName]


class PredictionRequest(BaseModel):
    instances: list[PredictionMatch] = Field(..., min_length=1)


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
    categorical_values_total: int
    unknown_categories_total: int
    instances_with_unknown_total: int
    unknown_category_rate: float


_metrics_lock = Lock()
_LATENCY_WINDOW_SIZE = 1000
_prediction_requests_total = 0
_prediction_errors_total = 0
_model_latency_total_ms = 0.0
_model_latency_samples: deque[float] = deque(maxlen=_LATENCY_WINDOW_SIZE)
_categorical_values_total = 0
_unknown_categories_total = 0
_instances_with_unknown_total = 0

_HOME_PAGE = """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Brawlédiction | Brawl Stars</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; background: #10131d; color: #f5f6fa; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px; box-sizing: border-box; background: linear-gradient(120deg, #10131d99, #10131d88), url("/static/arena-background.svg") center / cover fixed; }
    main { width: min(100%, 1080px); background: #1b2030e8; border: 1px solid #ffffff30; border-radius: 20px; padding: clamp(22px, 5vw, 40px); box-sizing: border-box; box-shadow: 0 24px 80px #0008; backdrop-filter: blur(8px); }
    .hero { text-align: center; }
    h1 { margin: 0 0 8px; font-size: clamp(1.8rem, 5vw, 2.7rem); letter-spacing: .02em; }
    .hero p { margin: 0; }
    p { color: #b7bfd3; line-height: 1.55; }
    .guide { margin: 24px auto 0; padding: 16px 20px; border: 1px solid #454e68; border-radius: 14px; background: #141827b8; }
    .guide h2 { margin: 0 0 12px; font-size: 1.05rem; }
    .guide ol { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 0; padding: 0; list-style: none; counter-reset: step; }
    .guide li { counter-increment: step; color: #d7dced; }
    .guide li::before { content: counter(step) ")"; margin-right: 8px; color: #b8adff; font-weight: 800; }
    form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 24px; margin-top: 24px; }
    label { display: grid; gap: 7px; color: #d7dced; font-size: .92rem; }
    input, select { min-width: 0; border: 1px solid #454e68; border-radius: 10px; padding: 12px; color: #fff; background: #111522; font: inherit; }
    #mode-select, #map-select { min-height: 58px; padding: 16px; font-size: 1.08rem; }
    input:focus, select:focus { outline: 2px solid #8a7dff; border-color: transparent; }
    .team-panel { min-width: 0; margin: 0; padding: 18px; border: 1px solid #454e68; border-radius: 14px; background: #141827b8; }
    .team-panel legend { padding: 0 8px; font-size: 1.15rem; font-weight: 750; }
    .brawler-picker { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
    .brawler-slot { min-width: 0; display: grid; gap: 8px; justify-items: center; }
    .brawler-portrait { width: clamp(68px, 9vw, 104px); height: clamp(68px, 9vw, 104px); object-fit: contain; border-radius: 14px; background: radial-gradient(circle, #ffffff20, #ffffff05 70%); }
    .brawler-slot select { width: 100%; padding: 10px 6px; font-size: .84rem; }
    .brawler-score-label { width: 100%; font-size: .76rem; }
    .rank-summary { display: flex; align-items: center; justify-content: center; gap: 16px; width: min(100%, 400px); min-height: 112px; box-sizing: border-box; margin: 20px auto 0; padding: 14px 20px; border: 1px solid #7d70cd; border-radius: 16px; background: linear-gradient(135deg, #24203c, #151a2a); text-align: left; }
    .rank-badge { width: 78px; height: 78px; object-fit: contain; filter: drop-shadow(0 5px 12px #0008); }
    .rank-summary-content { display: grid; gap: 3px; }
    .rank-summary-title { color: #b7bfd3; font-size: .82rem; }
    .rank-summary-average { color: #fff; font-size: 1.25rem; font-weight: 800; }
    .rank-summary output { color: #cabfff; font-weight: 700; }
    .model-note { grid-column: 1 / -1; margin: 0; font-size: .9rem; text-align: center; }
    #brawlers-status { color: #f5cf7a; }
    button { grid-column: 1 / -1; border: 0; border-radius: 10px; padding: 14px; color: #10131d; background: #a99dff; font: inherit; font-weight: 750; cursor: pointer; }
    button:disabled { opacity: .65; cursor: wait; }
    #result { margin-top: 24px; padding: clamp(20px, 4vw, 32px); border: 1px solid #ffffff25; border-radius: 18px; background: linear-gradient(135deg, #171d2d, #111522); text-align: center; }
    #result[hidden] { display: none; }
    .result-eyebrow { margin: 0 0 10px; color: #b8adff; font-size: .78rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
    .winner-banner { display: flex; align-items: center; justify-content: center; gap: 14px; min-height: 78px; padding: 10px; border: 1px solid #8a7dff80; border-radius: 14px; background: #a99dff18; }
    .winner-mark { font-size: 2rem; }
    #prediction { margin: 0; color: #fff; font-size: clamp(1.45rem, 4vw, 2rem); font-weight: 850; }
    .confidence-label { margin: 18px 0 8px; font-size: .88rem; }
    .confidence-track { height: 12px; overflow: hidden; border-radius: 999px; background: #343b50; }
    .confidence-bar { display: block; width: 0; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #8a7dff, #d6ceff); transition: width .35s ease; }
    #details { margin: 12px 0 0; font-size: .92rem; }
    #result.is-error .winner-banner { border-color: #ff828280; background: #ff828214; }
    #result.is-error .winner-mark { color: #ffaaaa; }
    .hint { margin-top: 22px; font-size: .85rem; }
    a { color: #b8adff; }
    @media (max-width: 760px) { form { grid-template-columns: 1fr; } .team-panel, .model-note, button { grid-column: 1; } .guide ol { grid-template-columns: 1fr; gap: 8px; } }
    @media (max-width: 420px) { body { padding: 12px; } .team-panel { padding: 12px 8px; } .brawler-picker { gap: 5px; } .brawler-slot select { font-size: .74rem; } .brawler-score-label { font-size: .68rem; } .rank-summary { gap: 10px; padding: 12px; } .rank-badge { width: 64px; height: 64px; } }
  </style>
</head>
<body>
  <main>
    <header class="hero">
      <h1>Brawlédiction</h1>
      <p>Le pronostiqueur de matchs Brawl Stars</p>
    </header>
    <section class="guide" aria-labelledby="guide-title">
      <h2 id="guide-title">Choisis :</h2>
      <ol>
        <li>Le mode</li>
        <li>La carte</li>
        <li>Les 6 brawlers</li>
        <li>Le score moyen en ranked</li>
      </ol>
    </section>
    <form id="prediction-form">
      <label>Mode
        <select id="mode-select" name="mode" required>
          <option value="brawlBall">Brawl Ball</option>
          <option value="bounty">Prime</option>
          <option value="gemGrab">Gem Grab</option>
          <option value="heist">Braquage</option>
          <option value="hotZone">Zone réservée</option>
          <option value="knockout">K.-O.</option>
        </select>
      </label>
      <label>Carte
        <select id="map-select" name="map" required></select>
      </label>
      <fieldset class="team-panel">
        <legend>Équipe 1</legend>
        <div class="brawler-picker" id="team-1-brawlers"></div>
        <div class="rank-summary" id="team-1-rank-summary" aria-live="polite">
          <img class="rank-badge" id="team-1-rank-badge" alt="">
          <div class="rank-summary-content">
            <span class="rank-summary-title">Moyenne Ranked de l’équipe</span>
            <strong class="rank-summary-average" id="team-1-average"></strong>
            <output id="team-1-rank"></output>
          </div>
        </div>
      </fieldset>
      <fieldset class="team-panel">
        <legend>Équipe 2</legend>
        <div class="brawler-picker" id="team-2-brawlers"></div>
        <div class="rank-summary" id="team-2-rank-summary" aria-live="polite">
          <img class="rank-badge" id="team-2-rank-badge" alt="">
          <div class="rank-summary-content">
            <span class="rank-summary-title">Moyenne Ranked de l’équipe</span>
            <strong class="rank-summary-average" id="team-2-average"></strong>
            <output id="team-2-rank"></output>
          </div>
        </div>
      </fieldset>
      <p class="model-note">Le score Ranked moyen est affiché à titre indicatif et ne participe pas à la prédiction, qui se base sur le mode, la carte et les six brawlers.</p>
      <p id="brawlers-status" class="model-note" role="status">Chargement des brawlers…</p>
      <button id="submit-button" type="submit" disabled>Chargement des brawlers…</button>
    </form>
    <section id="result" aria-live="polite" aria-atomic="true" hidden>
      <p class="result-eyebrow">Prédiction du match</p>
      <div class="winner-banner">
        <span class="winner-mark" id="winner-mark" aria-hidden="true">★</span>
        <p id="prediction"></p>
      </div>
      <p class="confidence-label">Confiance du modèle</p>
      <div class="confidence-track" role="progressbar" aria-label="Confiance de la prédiction" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <span class="confidence-bar" id="confidence-bar"></span>
      </div>
      <p id="details"></p>
    </section>
    <p class="hint">Fan content non officiel, non affilié à Supercell. Portraits via <a href="https://cdn.brawlify.com/" target="_blank" rel="noreferrer">Brawlify CDN</a>, badges Ranked via <a href="https://github.com/lot-xq/BSInfo-CDN/tree/main/ranked" target="_blank" rel="noreferrer">BSInfo-CDN</a>. <a href="/docs">Documentation de l’API</a></p>
  </main>
  <script>
    const form = document.querySelector("#prediction-form");
    const button = document.querySelector("#submit-button");
    const result = document.querySelector("#result");
    const prediction = document.querySelector("#prediction");
    const details = document.querySelector("#details");
    const winnerMark = document.querySelector("#winner-mark");
    const confidenceBar = document.querySelector("#confidence-bar");
    const confidenceTrack = document.querySelector(".confidence-track");
    const modeSelect = document.querySelector("#mode-select");
    const mapSelect = document.querySelector("#map-select");
    const brawlersStatus = document.querySelector("#brawlers-status");
    const mapsByMode = {
      bounty: ["Dry Season", "Hideout", "Layer Cake", "Shooting Star"],
      brawlBall: ["Center Stage", "Pinball Dreams", "Sneaky Fields", "Triple Dribble"],
      gemGrab: ["Double Swoosh", "Gem Fort", "Hard Rock Mine", "Undermine"],
      heist: ["Bridge Too Far", "Hot Potato", "Kaboom Canyon", "Safe Zone"],
      hotZone: ["Dueling Beetles", "Open Business", "Parallel Plays", "Ring of Fire"],
      knockout: ["Belle's Rock", "Flaring Phoenix", "New Horizons", "Out in the Open"]
    };
    const rankedTiers = [
      { min: 0, max: 749, label: "Bronze", image: "bronze" },
      { min: 750, max: 1499, label: "Argent", image: "silver" },
      { min: 1500, max: 2999, label: "Or", image: "gold" },
      { min: 3000, max: 4499, label: "Diamant", image: "diamond" },
      { min: 4500, max: 5999, label: "Mythique", image: "mythic" },
      { min: 6000, max: 8249, label: "Légendaire", image: "legendary" },
      { min: 8250, max: 11249, label: "Masters", image: "masters" },
      { min: 11250, max: Infinity, label: "Pro", image: "pro" }
    ];
    const rankBadgeBaseUrl = "https://raw.githubusercontent.com/lot-xq/BSInfo-CDN/main/ranked/";
    const numberFormat = new Intl.NumberFormat("fr-FR");
    const defaultPicks = {
      1: ["Shelly", "Colt", "Nita"],
      2: ["El Primo", "Poco", "Rosa"]
    };
    const brawlerSelects = [];

    function updateMapOptions() {
      const maps = mapsByMode[modeSelect.value] || [];
      const previousMap = mapSelect.value;
      mapSelect.replaceChildren(...maps.map((map) => {
        const option = document.createElement("option");
        option.value = map;
        option.textContent = map;
        return option;
      }));
      mapSelect.value = maps.includes(previousMap)
        ? previousMap
        : maps[0] || "";
    }

    modeSelect.addEventListener("change", updateMapOptions);
    updateMapOptions();

    function updateRank(team) {
      const output = document.querySelector(`#team-${team}-rank`);
      const averageOutput = document.querySelector(`#team-${team}-average`);
      const badge = document.querySelector(`#team-${team}-rank-badge`);
      const scores = [...document.querySelectorAll(`#team-${team}-brawlers input[type="number"]`)]
        .map((input) => input.valueAsNumber);
      if (scores.length !== 3 || scores.some((score) => !Number.isSafeInteger(score) || score < 0)) {
        averageOutput.textContent = "Saisis les scores des 3 joueurs.";
        output.textContent = "";
        badge.removeAttribute("src");
        badge.alt = "";
        return null;
      }
      const average = scores.reduce((sum, score) => sum + score, 0) / scores.length;
      const tier = rankedTiers.find((candidate) => average >= candidate.min && average <= candidate.max);
      const range = tier.max === Infinity
        ? `${numberFormat.format(tier.min)}+`
        : `${numberFormat.format(tier.min)}–${numberFormat.format(tier.max)}`;
      averageOutput.textContent = `${numberFormat.format(average)} points`;
      output.textContent = `${tier.label} · ${range}`;
      badge.src = `${rankBadgeBaseUrl}${tier.image}.png`;
      badge.alt = `Badge du rang ${tier.label}`;
      return { average, tier };
    }

    function updateBrawlerAvailability() {
      const selectedNames = new Set(
        brawlerSelects.map((select) => select.value).filter(Boolean)
      );
      brawlerSelects.forEach((select) => {
        for (const option of select.options) {
          option.disabled = Boolean(
            option.value && option.value !== select.value && selectedNames.has(option.value)
          );
        }
      });
    }

    function createBrawlerSlot(team, slot, catalogue, byName) {
      const card = document.createElement("div");
      card.className = "brawler-slot";

      const portrait = document.createElement("img");
      portrait.className = "brawler-portrait";
      portrait.alt = "";
      portrait.loading = "lazy";

      const select = document.createElement("select");
      select.id = `team-${team}-brawler-${slot}`;
      select.required = true;
      select.setAttribute("aria-label", `Brawler ${slot} de l’équipe ${team}`);
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "Choisir un brawler";
      select.append(placeholder);

      catalogue.forEach((brawler) => {
        const option = document.createElement("option");
        option.value = brawler.name.toLocaleLowerCase("en");
        option.textContent = brawler.name;
        select.append(option);
      });
      select.value = defaultPicks[team][slot - 1].toLocaleLowerCase("en");

      function updatePortrait() {
        const brawler = byName.get(select.value);
        if (!brawler) {
          portrait.removeAttribute("src");
          portrait.alt = "";
          return;
        }
        portrait.src = brawler.image_url;
        portrait.alt = `Portrait de ${brawler.name}`;
      }

      select.addEventListener("change", () => {
        updatePortrait();
        updateBrawlerAvailability();
      });
      updatePortrait();
      brawlerSelects.push(select);
      const scoreLabel = document.createElement("label");
      scoreLabel.className = "brawler-score-label";
      scoreLabel.textContent = `Score Ranked · joueur ${slot}`;
      const scoreInput = document.createElement("input");
      scoreInput.id = `team-${team}-score-${slot}`;
      scoreInput.type = "number";
      scoreInput.min = "0";
      scoreInput.step = "1";
      scoreInput.value = "6000";
      scoreInput.required = true;
      scoreInput.setAttribute("aria-label", `Score Ranked du joueur ${slot} de l’équipe ${team}`);
      scoreInput.addEventListener("input", () => updateRank(team));
      scoreLabel.append(scoreInput);
      card.append(portrait, select, scoreLabel);
      return card;
    }

    async function loadBrawlers() {
      const response = await fetch("/static/brawlers.json");
      if (!response.ok) throw new Error("Catalogue de brawlers indisponible.");
      const catalogueData = await response.json();
      if (!Array.isArray(catalogueData.brawlers) || catalogueData.brawlers.length < 6) {
        throw new Error("Catalogue de brawlers invalide.");
      }
      const catalogue = catalogueData.brawlers.filter((brawler) => {
        try {
          return new URL(brawler.image_url).hostname === "cdn.brawlify.com";
        } catch {
          return false;
        }
      });
      if (catalogue.length < 6) throw new Error("Images de brawlers invalides.");
      const byName = new Map(catalogue.map((brawler) => [
        brawler.name.toLocaleLowerCase("en"),
        brawler
      ]));
      [1, 2].forEach((team) => {
        const container = document.querySelector(`#team-${team}-brawlers`);
        defaultPicks[team].forEach((name, index) => {
          const key = name.toLocaleLowerCase("en");
          if (!byName.has(key)) throw new Error(`Image manquante pour ${name}.`);
          container.append(
            createBrawlerSlot(team, index + 1, catalogue, byName)
          );
        });
        updateRank(team);
      });
      updateBrawlerAvailability();
      brawlersStatus.hidden = true;
      button.disabled = false;
      button.textContent = "Prédire le vainqueur";
    }

    loadBrawlers().catch((error) => {
      brawlersStatus.textContent = error.message;
      button.disabled = true;
      button.textContent = "Sélection indisponible";
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      button.textContent = "Calcul en cours…";
      result.hidden = false;
      result.classList.remove("is-error");
      prediction.textContent = "Le modèle analyse le match…";
      details.textContent = "";
      winnerMark.textContent = "…";
      confidenceBar.style.width = "0%";
      confidenceTrack.setAttribute("aria-valuenow", "0");

      const instance = {
        mode: modeSelect.value,
        map: mapSelect.value,
        team_1_brawlers: [1, 2, 3].map((slot) => document.querySelector(`#team-1-brawler-${slot}`).value),
        team_2_brawlers: [1, 2, 3].map((slot) => document.querySelector(`#team-2-brawler-${slot}`).value)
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
        const rank = updateRank(winningTeam);
        const confidence = Math.max(0, Math.min(1, predictionItem.confidence));
        const confidencePercent = confidence * 100;
        result.dataset.winner = String(winningTeam);
        winnerMark.textContent = "★";
        prediction.textContent = `L’équipe ${winningTeam} est favorite !`;
        confidenceBar.style.width = `${confidencePercent}%`;
        confidenceTrack.setAttribute("aria-valuenow", confidencePercent.toFixed(0));
        details.textContent = `Moyenne Ranked : ${numberFormat.format(rank.average)} points · ${rank.tier.label} · Confiance : ${confidencePercent.toFixed(1)} % · Calculé en ${body.model_latency_ms.toFixed(2)} ms`;
      } catch (error) {
        result.classList.add("is-error");
        prediction.textContent = "La prédiction a échoué.";
        winnerMark.textContent = "!";
        confidenceBar.style.width = "0%";
        confidenceTrack.setAttribute("aria-valuenow", "0");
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
        info = get_model_info()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ready", "model_source": info.source}


@app.get("/model/info")
def model_info() -> dict[str, object]:
    """Provenance du modèle servi : source, données, empreintes et taille.

    ``pid`` désigne le processus qui exécute réellement le modèle (sous
    Windows, le ``python.exe`` d'un venv n'est qu'un lanceur) ; le benchmark
    l'utilise pour mesurer CPU et RSS du bon processus.
    """
    try:
        return {**get_model_info().to_dict(), "pid": os.getpid()}
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    with _metrics_lock:
        requests_total = _prediction_requests_total
        errors_total = _prediction_errors_total
        latency_total_ms = _model_latency_total_ms
        latency_samples = list(_model_latency_samples)
        categorical_values = _categorical_values_total
        unknown_categories = _unknown_categories_total
        instances_with_unknown = _instances_with_unknown_total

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
        categorical_values_total=categorical_values,
        unknown_categories_total=unknown_categories,
        instances_with_unknown_total=instances_with_unknown,
        unknown_category_rate=(
            unknown_categories / categorical_values if categorical_values else 0.0
        ),
    )


@app.exception_handler(RequestValidationError)
async def track_prediction_validation_error(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    global _prediction_requests_total, _prediction_errors_total

    if request.method == "POST" and request.url.path == "/predict":
        with _metrics_lock:
            _prediction_requests_total += 1
            _prediction_errors_total += 1

    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"detail": error.errors()}),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, http_request: Request) -> PredictionResponse:
    global _prediction_requests_total, _prediction_errors_total
    global _model_latency_total_ms, _categorical_values_total
    global _unknown_categories_total, _instances_with_unknown_total

    with _metrics_lock:
        _prediction_requests_total += 1

    matches = [
        BrawlMatch(
            mode=item.mode,
            map=item.map,
            team_1_brawlers=item.team_1_brawlers,
            team_2_brawlers=item.team_2_brawlers,
        )
        for item in request.instances
    ]
    log_details: dict[str, object] = {"batch_size": len(matches)}
    http_request.state.prediction_log = log_details
    try:
        predictions, model_latency_ms = predict_batch(matches)
        unknown_values, affected_instances = unknown_category_counts(matches)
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
        _categorical_values_total += 8 * len(matches)
        _unknown_categories_total += unknown_values
        _instances_with_unknown_total += affected_instances
    log_details.update(
        model_latency_ms=round(model_latency_ms, 4),
        unknown_categories=unknown_values,
    )

    return PredictionResponse(
        predictions=[
            PredictionItem(label=item.label, confidence=item.confidence)
            for item in predictions
        ],
        model_latency_ms=model_latency_ms,
    )
