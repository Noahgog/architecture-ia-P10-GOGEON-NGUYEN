"""Lance une campagne de benchmark complète en une commande.

1. démarre l'API (Uvicorn, 1 worker) avec l'artefact versionné ;
2. attend ``/health/ready`` ;
3. exécute ``--repetitions`` fois les concurrences demandées, entrelacées
   (C1 r1, C4 r1, C1 r2, ...) pour que les dérives de la machine touchent
   toutes les configurations de la même manière ;
4. agrège les répétitions (``summary.csv``) et trace la figure ;
5. arrête l'API.

Fonctionne sous Windows, macOS et Linux.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

from scripts.benchmark import power_state


def wait_until_ready(base_url: str, timeout_seconds: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{base_url}/health/ready", timeout=2.0).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"L'API {base_url} n'est pas prête après {timeout_seconds} s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Campagne de benchmark complète")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--concurrency", default="1,4")
    parser.add_argument("--batch-sizes", default="1,4,16")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--figure", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    power = power_state()
    if power["on_battery"]:
        print(
            "ATTENTION : machine sur batterie "
            f"({power['battery_percent']} %, CPU {power['cpu_freq_current_mhz']} MHz). "
            "Les fréquences CPU peuvent être bridées ; brancher le secteur pour "
            "une campagne de référence.",
            file=sys.stderr,
        )

    base_url = f"http://127.0.0.1:{args.port}"
    environment = {key: value for key, value in os.environ.items() if key != "BRAWL_DATA_PATH"}
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--log-level",
            "warning",
        ],
        env=environment,
    )
    served_pid: int | None = None
    try:
        wait_until_ready(base_url)
        # Sous Windows, le python.exe d'un venv lance le vrai interpréteur
        # dans un processus enfant : on récupère son PID pour l'arrêter aussi.
        served_pid = requests.get(f"{base_url}/model/info", timeout=5.0).json()["pid"]
        for repetition in range(1, args.repetitions + 1):
            for concurrency in args.concurrency.split(","):
                label = f"api_c{concurrency}_r{repetition}"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.benchmark",
                        "--url",
                        f"{base_url}/predict",
                        "--requests",
                        str(args.requests),
                        "--batch-sizes",
                        args.batch_sizes,
                        "--concurrency",
                        concurrency,
                        "--output-dir",
                        str(args.output_dir),
                        "--label",
                        label,
                    ],
                    env=environment,
                    check=True,
                )
    finally:
        if served_pid is not None and served_pid != server.pid:
            try:
                psutil.Process(served_pid).terminate()
            except psutil.NoSuchProcess:
                pass
        server.terminate()
        server.wait(timeout=10)

    summarize = [
        sys.executable,
        "-m",
        "scripts.summarize_benchmarks",
        "--input-dir",
        str(args.output_dir),
    ]
    if args.figure:
        summarize += ["--figure", str(args.figure)]
    subprocess.run(summarize, check=True)


if __name__ == "__main__":
    main()
