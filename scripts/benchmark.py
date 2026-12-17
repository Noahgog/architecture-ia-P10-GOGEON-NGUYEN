"""Benchmark modèle seul vs API HTTP, avec décomposition de l'overhead.

Pour chaque requête HTTP, trois temps sont relevés :

- ``api_ms`` : latence bout-en-bout vue par le client (connexion TCP locale,
  envoi, traitement serveur, réception) ;
- ``server_ms`` : temps passé dans l'application ASGI, lu dans l'en-tête
  ``x-server-time-ms`` ;
- ``server_model_ms`` : temps d'inférence pur, lu dans ``model_latency_ms``.

On en déduit l'overhead du framework (validation, thread pool, sérialisation)
= ``server_ms - server_model_ms`` et l'overhead transport/client
= ``api_ms - server_ms``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import psutil
import requests

from scripts.process_metrics import PeakRssSampler, ProcessTree
from src.brawl_model import BrawlMatch, get_model_info, predict_batch

WARMUP_REPETITIONS = 5
SERVER_TIME_HEADER = "x-server-time-ms"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark modèle seul et API HTTP")
    parser.add_argument("--url", default="http://127.0.0.1:8001/predict")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--batch-sizes", default="1,4,16")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Nombre de requêtes HTTP exécutées simultanément",
    )
    parser.add_argument(
        "--server-pid",
        type=int,
        help=(
            "PID du processus API pour mesurer son CPU et sa mémoire RSS. "
            "Par défaut, le PID publié par /model/info si l'API est locale."
        ),
    )
    parser.add_argument(
        "--server-tree-pid",
        type=int,
        help=(
            "PID racine du serveur : CPU et RSS sont additionnés sur ce "
            "processus et tous ses descendants (plusieurs workers Uvicorn)"
        ),
    )
    parser.add_argument(
        "--no-server-metrics",
        action="store_true",
        help="Ne pas mesurer CPU/RSS du serveur",
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument(
        "--label",
        help="Préfixe des fichiers produits (par défaut benchmark_<horodatage>)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--allow-sample-data",
        action="store_true",
        help=(
            "Autorise un modèle entraîné sur moins de lignes que le seuil "
            "représentatif (démonstration uniquement)"
        ),
    )
    return parser.parse_args()


SAMPLE = BrawlMatch(
    mode="brawlBall",
    map="Sneaky Fields",
    team_1_brawlers=("Shelly", "Colt", "Nita"),
    team_2_brawlers=("El Primo", "Poco", "Rosa"),
)


@dataclass(frozen=True)
class RequestResult:
    api_ms: float
    failed: bool
    server_ms: float | None = None
    server_model_ms: float | None = None
    started_s: float = 0.0


@dataclass(frozen=True)
class ApiRunResult:
    results: list[RequestResult]
    wall_time_seconds: float
    cpu_percent: float
    memory_rss_mb: float
    server_cpu_percent: float | None
    server_memory_rss_mb: float | None
    client_memory_peak_mb: float
    server_memory_peak_mb: float | None

    @property
    def latencies(self) -> list[float]:
        return [result.api_ms for result in self.results]

    @property
    def errors(self) -> int:
        return sum(result.failed for result in self.results)


def percentile(values: list[float], value: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * value
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + (
        ordered[upper_index] - ordered[lower_index]
    ) * fraction


def base_url_from(url: str) -> str:
    return url.rstrip("/").removesuffix("/predict")


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def resolve_server_pid(
    url: str,
    explicit_pid: int | None,
    server_info: dict[str, object],
    disabled: bool = False,
) -> int | None:
    """PID à surveiller : explicite, sinon celui publié par une API locale."""
    if disabled:
        return None
    if explicit_pid is not None:
        return explicit_pid
    if urlparse(url).hostname in LOOPBACK_HOSTS and isinstance(server_info.get("pid"), int):
        return int(server_info["pid"])  # type: ignore[arg-type]
    return None


def check_model_consistency(
    base_url: str,
    timeout: float,
    allow_sample_data: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    """Vérifie que le serveur et le benchmark servent le même modèle représentatif.

    Sans cette vérification, la campagne du 16/12/2026 a mesuré l'API avec le
    modèle de démonstration (12 lignes) au lieu du modèle évalué.
    """
    response = requests.get(f"{base_url}/model/info", timeout=timeout)
    response.raise_for_status()
    server_info = response.json()
    local_info = get_model_info().to_dict()

    identity_keys = ("source", "data_sha256", "artifact_sha256")
    mismatched = [
        key for key in identity_keys if server_info.get(key) != local_info.get(key)
    ]
    if mismatched:
        raise RuntimeError(
            "Le serveur et le benchmark n'utilisent pas le même modèle "
            f"(différences : {', '.join(mismatched)}). Lancer les deux avec la "
            "même configuration (artefact ou BRAWL_DATA_PATH)."
        )
    if not server_info.get("representative") and not allow_sample_data:
        raise RuntimeError(
            f"Le modèle servi n'a été entraîné que sur "
            f"{server_info.get('training_rows')} lignes ({server_info.get('data_path')}) : "
            "ses mesures ne représentent pas le service. Utiliser l'artefact "
            "entraîné ou passer --allow-sample-data pour une démonstration."
        )
    return server_info, local_info


def run_model(batch: list[BrawlMatch], repetitions: int) -> list[float]:
    for _ in range(WARMUP_REPETITIONS):
        predict_batch(batch)
    latencies = []
    for _ in range(repetitions):
        started = time.perf_counter()
        predict_batch(batch)
        latencies.append((time.perf_counter() - started) * 1000)
    return latencies


def request_api(
    url: str,
    batch: list[BrawlMatch],
    timeout: float,
) -> RequestResult:
    started = time.perf_counter()
    try:
        response = requests.post(
            url,
            json={"instances": [instance.__dict__ for instance in batch]},
            timeout=timeout,
        )
    except requests.RequestException:
        return RequestResult(
            api_ms=(time.perf_counter() - started) * 1000,
            failed=True,
            started_s=started,
        )
    api_ms = (time.perf_counter() - started) * 1000
    if response.status_code >= 400:
        return RequestResult(api_ms=api_ms, failed=True, started_s=started)

    server_header = response.headers.get(SERVER_TIME_HEADER)
    try:
        server_model_ms = float(response.json()["model_latency_ms"])
    except (ValueError, KeyError, TypeError):
        server_model_ms = None
    return RequestResult(
        api_ms=api_ms,
        failed=False,
        server_ms=float(server_header) if server_header is not None else None,
        server_model_ms=server_model_ms,
        started_s=started,
    )


def run_api(
    url: str,
    batch: list[BrawlMatch],
    repetitions: int,
    concurrency: int,
    timeout: float,
    server_pid: int | None = None,
    server_tree: bool = False,
) -> ApiRunResult:
    for _ in range(WARMUP_REPETITIONS):
        if request_api(url, batch, timeout).failed:
            raise RuntimeError(f"API warm-up request failed for {url}")

    process = psutil.Process()
    process.cpu_percent()
    if server_pid is None:
        server_process = None
    elif server_tree:
        server_process = ProcessTree(server_pid)
    else:
        server_process = psutil.Process(server_pid)
    if server_process is not None:
        server_process.cpu_percent()

    with ExitStack() as sampler_stack:
        client_memory_sampler = sampler_stack.enter_context(PeakRssSampler(process))
        server_memory_sampler = (
            sampler_stack.enter_context(PeakRssSampler(server_process))
            if server_process is not None
            else None
        )
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            results = list(
                executor.map(
                    lambda _: request_api(url, batch, timeout),
                    range(repetitions),
                )
            )
        wall_time_seconds = time.perf_counter() - started

    return ApiRunResult(
        results=results,
        wall_time_seconds=wall_time_seconds,
        cpu_percent=process.cpu_percent(),
        memory_rss_mb=process.memory_info().rss / (1024 * 1024),
        server_cpu_percent=(
            server_process.cpu_percent() if server_process is not None else None
        ),
        server_memory_rss_mb=(
            server_process.memory_info().rss / (1024 * 1024)
            if server_process is not None
            else None
        ),
        client_memory_peak_mb=client_memory_sampler.peak_rss_bytes / (1024 * 1024),
        server_memory_peak_mb=(
            server_memory_sampler.peak_rss_bytes / (1024 * 1024)
            if server_memory_sampler is not None
            else None
        ),
    )


def _rounded(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None


def _median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def summarize(
    batch_size: int,
    model_latencies: list[float],
    api_run: ApiRunResult,
    requests_count: int,
    concurrency: int,
) -> dict[str, object]:
    """Agrège une configuration (batch, concurrence) en une ligne de CSV."""
    api_latencies = api_run.latencies
    model_median = statistics.median(model_latencies)
    api_median = statistics.median(api_latencies)

    timed = [
        result
        for result in api_run.results
        if not result.failed
        and result.server_ms is not None
        and result.server_model_ms is not None
    ]
    server_ms = [result.server_ms for result in timed]
    server_model_ms = [result.server_model_ms for result in timed]
    framework_ms = [result.server_ms - result.server_model_ms for result in timed]
    transport_ms = [result.api_ms - result.server_ms for result in timed]
    service_overhead_ms = [result.api_ms - result.server_model_ms for result in timed]
    service_overhead_median = _median_or_none(service_overhead_ms)  # type: ignore[arg-type]

    return {
        "batch_size": batch_size,
        "requests": requests_count,
        "concurrency": concurrency,
        "model_median_ms": round(model_median, 4),
        "model_p50_ms": round(percentile(model_latencies, 0.50), 4),
        "model_p95_ms": round(percentile(model_latencies, 0.95), 4),
        "model_p99_ms": round(percentile(model_latencies, 0.99), 4),
        "api_median_ms": round(api_median, 4),
        "api_p50_ms": round(percentile(api_latencies, 0.50), 4),
        "api_p95_ms": round(percentile(api_latencies, 0.95), 4),
        "api_p99_ms": round(percentile(api_latencies, 0.99), 4),
        "overhead_median_ms": round(api_median - model_median, 4),
        "server_median_ms": _rounded(_median_or_none(server_ms)),  # type: ignore[arg-type]
        "server_model_median_ms": _rounded(_median_or_none(server_model_ms)),  # type: ignore[arg-type]
        "framework_overhead_median_ms": _rounded(_median_or_none(framework_ms)),
        "transport_overhead_median_ms": _rounded(_median_or_none(transport_ms)),
        "service_overhead_median_ms": _rounded(service_overhead_median),
        "service_overhead_p95_ms": (
            round(percentile(service_overhead_ms, 0.95), 4) if timed else None
        ),
        "service_overhead_share_pct": (
            round(100 * service_overhead_median / api_median, 2)
            if service_overhead_median is not None
            else None
        ),
        "decomposed_requests": len(timed),
        "throughput_req_s": round(requests_count / api_run.wall_time_seconds, 4),
        "throughput_instances_s": round(
            requests_count * batch_size / api_run.wall_time_seconds, 4
        ),
        "error_rate": round(api_run.errors / requests_count, 4),
        "cpu_percent": round(api_run.cpu_percent, 4),
        "memory_rss_mb": round(api_run.memory_rss_mb, 4),
        "server_cpu_percent": _rounded(api_run.server_cpu_percent),
        "server_memory_rss_mb": _rounded(api_run.server_memory_rss_mb),
        "memory_peak_rss_mb": round(api_run.client_memory_peak_mb, 4),
        "server_memory_peak_rss_mb": _rounded(api_run.server_memory_peak_mb),
    }


def cpu_model_name() -> str:
    """Nom commercial du CPU, au mieux selon l'OS."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor()


def windows_processor_performance_pct() -> float | None:
    """Performance CPU effective en % de la fréquence de base (Windows).

    Sous Windows, ``psutil.cpu_freq()`` renvoie la fréquence de base, pas la
    fréquence réelle ; le compteur « % Processor Performance » inclut le
    turbo et le bridage (100 % = fréquence de base).
    """
    if sys.platform != "win32":
        return None
    try:
        output = subprocess.run(
            [
                "typeperf",
                r"\Processor Information(_Total)\% Processor Performance",
                "-sc",
                "1",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        for line in output.splitlines():
            fields = [field.strip('"') for field in line.split('","')]
            if len(fields) == 2:
                try:
                    return round(float(fields[1].rstrip('"')), 1)
                except ValueError:
                    continue
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def power_state() -> dict[str, object]:
    """Alimentation et fréquence CPU : un portable sur batterie peut être bridé."""
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    frequency = psutil.cpu_freq()
    return {
        "on_battery": (not battery.power_plugged) if battery is not None else None,
        "battery_percent": battery.percent if battery is not None else None,
        # Sous Windows, psutil renvoie ici la fréquence de base du CPU.
        "cpu_freq_reported_mhz": frequency.current if frequency is not None else None,
        "processor_performance_pct_of_base": windows_processor_performance_pct(),
    }


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> None:
    args = parse_args()
    if args.requests < 30:
        raise ValueError("--requests doit valoir au moins 30 (protocole ESEO)")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if args.server_pid is not None and args.server_pid < 1:
        raise ValueError("--server-pid must be positive")
    if args.server_tree_pid is not None and args.server_pid is not None:
        raise ValueError("--server-pid et --server-tree-pid sont exclusifs")

    server_info, local_info = check_model_consistency(
        base_url_from(args.url), args.timeout, args.allow_sample_data
    )
    server_tree = args.server_tree_pid is not None and not args.no_server_metrics
    server_pid = resolve_server_pid(
        args.url,
        args.server_tree_pid if server_tree else args.server_pid,
        server_info,
        args.no_server_metrics,
    )
    server_tree_pids = ProcessTree(server_pid).pids if server_tree else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = args.label or f"benchmark_{timestamp}"
    rows = []
    raw_rows = []

    for batch_size in (int(value) for value in args.batch_sizes.split(",")):
        batch = [SAMPLE] * batch_size
        model_latencies = run_model(batch, args.requests)
        api_run = run_api(
            args.url,
            batch,
            args.requests,
            args.concurrency,
            args.timeout,
            server_pid,
            server_tree,
        )
        rows.append(
            summarize(batch_size, model_latencies, api_run, args.requests, args.concurrency)
        )
        first_start = min(result.started_s for result in api_run.results)
        for index, (model_ms, result) in enumerate(
            zip(model_latencies, api_run.results), start=1
        ):
            raw_rows.append(
                {
                    "batch_size": batch_size,
                    "concurrency": args.concurrency,
                    "request_index": index,
                    "start_offset_s": round(result.started_s - first_start, 4),
                    "standalone_model_ms": round(model_ms, 4),
                    "api_ms": round(result.api_ms, 4),
                    "server_ms": _rounded(result.server_ms),
                    "server_model_ms": _rounded(result.server_model_ms),
                    "failed": int(result.failed),
                }
            )

    output = args.output_dir / f"{prefix}.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / f"{prefix}_raw.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    metadata = {
        "timestamp_utc": timestamp,
        "git_commit": git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": cpu_model_name(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_ram_gib": round(psutil.virtual_memory().total / 1024**3, 2),
        "power": power_state(),
        "server_model": server_info,
        "benchmark_model": local_info,
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "fastapi",
                "uvicorn",
                "numpy",
                "psutil",
                "requests",
                "scikit-learn",
                "joblib",
            )
        },
        "url": args.url,
        "requests": args.requests,
        "warmup_repetitions": WARMUP_REPETITIONS,
        "batch_sizes": args.batch_sizes,
        "concurrency": args.concurrency,
        "server_pid": server_pid,
        "server_metrics_scope": (
            None
            if server_pid is None
            else "process_tree" if server_tree else "process"
        ),
        "server_tree_pids": server_tree_pids,
        "http_client": "requests.post, nouvelle connexion TCP par requête",
    }
    (args.output_dir / f"{prefix}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Résultats écrits dans {output}")


if __name__ == "__main__":
    main()
