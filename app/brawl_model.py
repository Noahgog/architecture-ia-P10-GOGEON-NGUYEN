from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(
    os.getenv(
        "BRAWL_DATA_PATH",
        str(PROJECT_ROOT / "data/brawlstars_ranked_sample.csv"),
    )
)

CATEGORICAL_FEATURES = [0, 1]
NUMERIC_FEATURES = [2, 3, 4, 5]


@dataclass(frozen=True)
class BrawlMatch:
    mode: str
    map: str
    team_1_avg_elo: float
    team_2_avg_elo: float
    team_1_avg_power: float
    team_2_avg_power: float


@dataclass(frozen=True)
class Prediction:
    label: int
    confidence: float


def read_training_data(path: Path) -> tuple[list[list[object]], list[int]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Training data not found at {path}. Run "
            "`python -m scripts.prepare_brawl_data --limit 100000` first."
        )

    rows: list[list[object]] = []
    labels: list[int] = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = {
            "mode",
            "map",
            "team_1_avg_elo",
            "team_2_avg_elo",
            "team_1_avg_power",
            "team_2_avg_power",
            "team_1_win",
        }
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Training data is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Training data row {line_number} has extra values")
            try:
                mode = row["mode"].strip()
                map_name = row["map"].strip()
                numeric_features = [
                    float(row["team_1_avg_elo"]),
                    float(row["team_2_avg_elo"]),
                    float(row["team_1_avg_power"]),
                    float(row["team_2_avg_power"]),
                ]
                label = int(row["team_1_win"])
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Training data row {line_number} contains invalid values"
                ) from error

            if not mode or not map_name:
                raise ValueError(
                    f"Training data row {line_number} has an empty mode or map"
                )
            if not all(math.isfinite(value) for value in numeric_features):
                raise ValueError(
                    f"Training data row {line_number} contains "
                    "non-finite numeric values"
                )
            if label not in (0, 1):
                raise ValueError(
                    f"Training data row {line_number} has a label outside 0 and 1"
                )

            rows.append(
                [
                    mode,
                    map_name,
                    *numeric_features,
                ]
            )
            labels.append(label)
    if len(set(labels)) < 2:
        raise ValueError("Training data must contain both winning classes")
    return rows, labels


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def build_model(path: Path = DATA_PATH) -> Pipeline:
    rows, labels = read_training_data(path)
    model = build_pipeline()
    model.fit(rows, labels)
    return model


_MODEL: Pipeline | None = None
_MODEL_LOCK = Lock()


def get_model() -> Pipeline:
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = build_model()
    return _MODEL


def predict_batch(
    instances: list[BrawlMatch],
) -> tuple[list[Prediction], float]:
    started = perf_counter()
    probabilities = get_model().predict_proba(
        [
            [
                instance.mode,
                instance.map,
                instance.team_1_avg_elo,
                instance.team_2_avg_elo,
                instance.team_1_avg_power,
                instance.team_2_avg_power,
            ]
            for instance in instances
        ]
    )
    elapsed_ms = (perf_counter() - started) * 1000
    labels = np.argmax(probabilities, axis=1)
    return [
        Prediction(
            label=int(label),
            confidence=float(probabilities[index, label]),
        )
        for index, label in enumerate(labels)
    ], elapsed_ms
