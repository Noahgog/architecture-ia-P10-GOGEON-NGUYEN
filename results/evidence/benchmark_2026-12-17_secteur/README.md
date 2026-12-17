# Campagne API du 17/12/2026 — sur secteur (référence)

Commande exécutée depuis la racine du dépôt (commit `641a77e`) :

```bash
python -m scripts.run_campaign --output-dir results/evidence/benchmark_2026-12-17_secteur
python -m scripts.summarize_benchmarks --input-dir results/evidence/benchmark_2026-12-17_secteur \
  --figure docs/benchmark_overhead.svg \
  --subtitle "Intel Core Ultra 7 155H sur secteur · 5 répétitions × 200 requêtes · segments : médianes par requête (ms)"
```

| Élément | Valeur |
|---|---|
| Machine | Intel Core Ultra 7 155H (6 P + 8 E + 2 LP-E cœurs, 22 threads), 15,4 GiB, Windows 11 (build 26300) |
| Alimentation | secteur, plan « Équilibré » ; performance CPU relevée avant chaque exécution : 112 à 220 % de la fréquence de base (champ `power.processor_performance_pct_of_base`) |
| Logiciel | Python 3.11.8, FastAPI 0.115.6, Uvicorn 0.34.0, scikit-learn 1.6.1, joblib 1.4.2 |
| Modèle servi | `artifacts/model.joblib`, SHA-256 `502804cd…`, 15 890 lignes d'entraînement, 678 caractéristiques |
| Plan | batch 1, 4, 16 × concurrence 1, 4 ; 5 échauffements + 200 requêtes ; 5 répétitions entrelacées |
| Client | `requests.post`, nouvelle connexion TCP par requête, loopback |

## Fichiers

- `api_c<C>_r<R>.csv` : une ligne par batch, agrégats de la répétition R à la
  concurrence C ;
- `api_c<C>_r<R>_raw.csv` : une ligne par requête (`api_ms`, `server_ms`,
  `server_model_ms`, latence du modèle seul, instant de départ, échec) ;
- `api_c<C>_r<R>.json` : métadonnées (machine, alimentation, versions,
  provenance des modèles servi et local, PID serveur) ;
- `summary.csv` : médiane des 5 répétitions et [min, max].
