from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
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
# Un BRAWL_DATA_PATH explicite force le réentraînement au démarrage;
# sinon l'artefact versionné est chargé s'il existe.
DATA_PATH_FROM_ENV = "BRAWL_DATA_PATH" in os.environ
MODEL_PATH = Path(
    os.getenv("BRAWL_MODEL_PATH", str(PROJECT_ROOT / "artifacts/model.joblib"))
)
# En dessous de ce nombre de lignes, le modèle est considéré comme un modèle
# de démonstration : ses mesures ne représentent pas le service réel.
MIN_REPRESENTATIVE_TRAINING_ROWS = 1000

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


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path) -> str:
    """Chemin relatif au projet si possible, pour ne pas exposer l'arborescence locale."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def metadata_path_for(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.stem}_metadata.json")


@dataclass(frozen=True)
class ModelInfo:
    """Provenance du modèle servi, exposée par /model/info et les benchmarks."""

    source: str
    model_path: str | None
    data_path: str
    data_sha256: str
    training_rows: int
    representative: bool
    encoded_feature_count: int
    artifact_sha256: str | None
    artifact_size_bytes: int | None
    load_seconds: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_artifact(model_path: Path) -> tuple[Pipeline, dict[str, object]]:
    """Charge un artefact joblib après vérification de son empreinte SHA-256.

    joblib/pickle peut exécuter du code au chargement : seul un artefact dont
    l'empreinte correspond aux métadonnées produites par
    ``scripts.train_model`` est accepté.
    """
    metadata_path = metadata_path_for(model_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run "
            "`python -m scripts.train_model` first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    actual_sha256 = file_sha256(model_path)
    if actual_sha256 != metadata.get("artifact_sha256"):
        raise ValueError(
            f"Model artifact {model_path} does not match the SHA-256 recorded "
            f"in {metadata_path}"
        )
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise ValueError(f"Model artifact {model_path} is not a scikit-learn Pipeline")
    return model, metadata


def load_model(
    model_path: Path = MODEL_PATH,
    data_path: Path = DATA_PATH,
    prefer_data: bool = DATA_PATH_FROM_ENV,
) -> tuple[Pipeline, ModelInfo]:
    """Charge l'artefact versionné, ou entraîne depuis le CSV en repli."""
    started = perf_counter()
    if model_path.exists() and not prefer_data:
        model, metadata = load_artifact(model_path)
        training_rows = int(metadata["train_samples"])
        info = ModelInfo(
            source="artifact",
            model_path=display_path(model_path),
            data_path=str(metadata["data_path"]),
            data_sha256=str(metadata["data_sha256"]),
            training_rows=training_rows,
            representative=training_rows >= MIN_REPRESENTATIVE_TRAINING_ROWS,
            encoded_feature_count=int(model.named_steps["classifier"].n_features_in_),
            artifact_sha256=str(metadata["artifact_sha256"]),
            artifact_size_bytes=model_path.stat().st_size,
            load_seconds=round(perf_counter() - started, 4),
        )
        return model, info

    rows, labels = read_training_data(data_path)
    model = build_pipeline()
    model.fit(rows, labels)
    training_rows = len(rows)
    info = ModelInfo(
        source="trained_at_startup",
        model_path=None,
        data_path=display_path(data_path),
        data_sha256=file_sha256(data_path),
        training_rows=training_rows,
        representative=training_rows >= MIN_REPRESENTATIVE_TRAINING_ROWS,
        encoded_feature_count=int(model.named_steps["classifier"].n_features_in_),
        artifact_sha256=None,
        artifact_size_bytes=None,
        load_seconds=round(perf_counter() - started, 4),
    )
    return model, info


_MODEL: Pipeline | None = None
_MODEL_INFO: ModelInfo | None = None
_MODEL_LOCK = Lock()


def _ensure_model_loaded() -> None:
    global _MODEL, _MODEL_INFO
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL, _MODEL_INFO = load_model()


def get_model() -> Pipeline:
    _ensure_model_loaded()
    assert _MODEL is not None
    return _MODEL


def get_model_info() -> ModelInfo:
    _ensure_model_loaded()
    assert _MODEL_INFO is not None
    return _MODEL_INFO


def _match_values(instance: BrawlMatch) -> list[str]:
    """Valeurs catégorielles d'un match, normalisées comme à l'entraînement."""
    return [
        instance.mode,
        instance.map,
        *(brawler.casefold() for brawler in instance.team_1_brawlers),
        *(brawler.casefold() for brawler in instance.team_2_brawlers),
    ]


_KNOWN_CATEGORIES: tuple[int, list[frozenset[str]]] | None = None


def known_categories() -> list[frozenset[str]]:
    """Catégories vues à l'entraînement, une liste par colonne du one-hot."""
    global _KNOWN_CATEGORIES
    model = get_model()
    if _KNOWN_CATEGORIES is None or _KNOWN_CATEGORIES[0] != id(model):
        encoder = model.named_steps["preprocessor"].named_transformers_["categorical"]
        _KNOWN_CATEGORIES = (
            id(model),
            [frozenset(str(value) for value in column) for column in encoder.categories_],
        )
    return _KNOWN_CATEGORIES[1]


def unknown_category_counts(instances: list[BrawlMatch]) -> tuple[int, int]:
    """Nombre de valeurs inconnues et de matchs touchés dans un batch.

    Le ``OneHotEncoder`` ignore en silence une catégorie absente de
    l'entraînement (``handle_unknown="ignore"``) : la prédiction est alors
    calculée sans cette information. Ce compteur rend cette dérive visible.
    """
    categories = known_categories()
    unknown_values = 0
    affected_instances = 0
    for instance in instances:
        unknown = sum(
            value not in known
            for value, known in zip(_match_values(instance), categories)
        )
        unknown_values += unknown
        affected_instances += unknown > 0
    return unknown_values, affected_instances


def predict_batch(
    instances: list[BrawlMatch],
) -> tuple[list[Prediction], float]:
    started = perf_counter()
    probabilities = get_model().predict_proba(
        [_match_values(instance) for instance in instances]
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
