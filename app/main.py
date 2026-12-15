from __future__ import annotations

import math
from collections import deque
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.brawl_model import BrawlMatch, get_model, predict_batch

app = FastAPI(
    title="P10 IA as a Service",
    version="0.1.0",
    description="API de prédiction du vainqueur d'un match Brawl Stars.",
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
