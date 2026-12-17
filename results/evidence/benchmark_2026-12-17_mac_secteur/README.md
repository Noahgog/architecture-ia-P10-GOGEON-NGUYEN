# Campagne API Apple M5 — 17/12/2026, sur secteur

Campagne de référence sur la machine de développement et de démonstration.
Les 10 fichiers JSON confirment l'alimentation secteur (`power.on_battery:
false`) et l'identité de l'artefact servi et benchmarké : SHA-256
`502804cdedf7d3b3ac846bbc8100c77083f7908ba55c1ad26a0c09a77ac94e5c`,
15 890 lignes d'entraînement et 678 caractéristiques.

| Élément | Valeur |
|---|---|
| Machine | Apple M5, 10 CPU logiques, 16 GiB |
| Système / Python | macOS 27.3, Python 3.9.6 |
| Alimentation | Secteur (`on_battery=false`), batterie à 97 % au premier relevé |
| Logiciel | FastAPI 0.115.6, Uvicorn 0.34.0, scikit-learn 1.6.1, joblib 1.5.3, NumPy 2.0.2 |
| Données | 19 863 lignes source, SHA-256 `5c6b0fd078b1d13250eda1d6ccd763c504dcc97255903b7efc29b91176073291` |
| Artefact | 17 473 octets, SHA-256 `502804cdedf7d3b3ac846bbc8100c77083f7908ba55c1ad26a0c09a77ac94e5c` |
| Plan | Batch 1, 4, 16 × concurrence 1, 4; 5 échauffements + 200 mesures; 5 répétitions entrelacées |
| Client | `requests.post`, nouvelle connexion TCP par requête, loopback |
| Commit lu par la campagne | `08dc42c8f136f91d3743b12690468202c67ae3d8` |

Commande exécutée depuis la racine du dépôt :

```bash
python -m scripts.run_campaign \
  --output-dir results/evidence/benchmark_2026-12-17_mac_secteur \
  --figure docs/benchmark_overhead_mac.svg
```

Le `summary.csv` donne la médiane des cinq répétitions et leurs plages; les
`*_raw.csv` conservent les temps par requête. La part de requêtes avec
`api_ms - server_ms > 15 ms` est de 0/3 000 (0 %) en C1 et 1/3 000 (0,03 %)
en C4; elle est de 0/1 000 en C1/B1. Les résultats sont comparés séparément
à la campagne Intel Windows sur secteur et aux campagnes sur batterie.
