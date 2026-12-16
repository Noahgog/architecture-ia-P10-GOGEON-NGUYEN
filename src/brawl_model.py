from __future__ import annotations

import csv
import json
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
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs/model_config.json"
DATA_PATH = Path(
    os.getenv(
        "BRAWL_DATA_PATH",
        str(PROJECT_ROOT / "data/brawlstars_ranked_sample.csv"),
    )
)

CATEGORICAL_FEATURES = list(range(8))

MATCH_COLUMNS = [
    "mode",
    "map",
    "team_1_brawler_1",
    "team_1_brawler_2",
    "team_1_brawler_3",
    "team_2_brawler_1",
    "team_2_brawler_2",
    "team_2_brawler_3",
]


def model_config() -> dict[str, object]:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)


@dataclass(frozen=True)
class BrawlMatch:
    mode: str
    map: str
    team_1_brawlers: tuple[str, str, str]
    team_2_brawlers: tuple[str, str, str]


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
        required_columns = {*MATCH_COLUMNS, "team_1_win"}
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
                brawlers = [
                    row[column].strip().casefold()
                    for column in MATCH_COLUMNS[2:]
                ]
                label = int(row["team_1_win"])
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Training data row {line_number} contains invalid values"
                ) from error

            if not mode or not map_name or not all(brawlers):
                raise ValueError(
                    f"Training data row {line_number} has an empty category"
                )
            if label not in (0, 1):
                raise ValueError(
                    f"Training data row {line_number} has a label outside 0 and 1"
                )

            rows.append(
                [
                    mode,
                    map_name,
                    *brawlers,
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
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_pipeline() -> Pipeline:
    configuration = model_config()
    baseline = configuration["baseline"]
    classifier = baseline["classifier"]
    return Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    C=float(classifier["C"]),
                    max_iter=int(classifier["max_iter"]),
                    class_weight=str(classifier["class_weight"]),
                    random_state=int(configuration["random_state"]),
                ),
            ),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    configuration = model_config()
    variant = configuration["variant"]
    classifier = variant["classifier"]
    return Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=int(classifier["n_estimators"]),
                    class_weight=str(classifier["class_weight"]),
                    random_state=int(configuration["random_state"]),
                    n_jobs=int(classifier["n_jobs"]),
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
                *(brawler.casefold() for brawler in instance.team_1_brawlers),
                *(brawler.casefold() for brawler in instance.team_2_brawlers),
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
