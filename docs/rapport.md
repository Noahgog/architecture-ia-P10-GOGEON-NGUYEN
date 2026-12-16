# Rapport P10 — IA as a Service

**Noah Gogeon & Enzo Nguyen — ESEO**

**Dépôt public GitHub :** https://github.com/Noahgog/architecture-ia-P10-GOGEON-NGUYEN

## 01. Produit

Brawlédiction prédit l'équipe gagnante d'un set Ranked à partir du mode, de la carte et des six brawlers. Le client envoie une requête `POST /predict`, FastAPI valide les données, le pipeline encode les catégories, puis la régression logistique renvoie l'équipe prédite, sa confiance et la latence.

Les scores Ranked affichés sont indicatifs et n'alimentent pas le modèle.

**Application locale :** <http://127.0.0.1:8001/>

![Interface Brawlédiction](interface-home.png)

## 02. Données et reproductibilité

- Dataset : EliF77/brawlstars-ranked, configuration `season56`
- Révision : `413456f142b8e9a14d96da65ab9e51a0e25ea922`
- 20 000 premières entrées examinées
- 19 875 lignes valides, 6 modes, 24 cartes, 108 brawlers
- 9 837 défaites et 10 038 victoires
- Séparation stratifiée 80/20, `random_state=42`
- 15 900 lignes d'entraînement et 3 975 lignes de test

## 03. Environnement

- macOS 27.0.1, Apple M5, 10 CPU logiques, 16 GiB de RAM
- Python 3.9.6
- FastAPI 0.115.6, scikit-learn 1.6.1, NumPy 2.0.2
- Datasets 3.2.0, Requests 2.32.3, psutil 6.1.1
- CPU uniquement, float64, aucun GPU/CUDA/FPGA
- Mesures sur loopback, hors conteneur

## 04. Baseline

| Modèle | Accuracy | Balanced accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Régression logistique | 53,61 % | 53,62 % | 54,18 % | 52,89 % | 53,53 % | 56,72 % |
| Forêt aléatoire | 55,77 % | 55,76 % | 56,17 % | 56,67 % | 56,42 % | 56,89 % |
| Baseline majoritaire | 50,52 % | 50,00 % | 50,52 % | 100 % | 67,12 % | 50,00 % |

La baseline prédite toujours la classe majoritaire du jeu d'entraînement.

## 05. Comparaison des variantes

| Variante | Entraînement | Inférence p50/p95 | Débit | Pickle | Pic RSS |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,0649 s | 1,6327 / 1,7593 ms | 603,55 préd./s | 12 995 octets | 175,61 MiB |
| Random Forest ×200 | 9,8388 s | 8,5391 / 8,7302 ms | 117,12 préd./s | 211 478 873 octets | 602,58 MiB |

Les deux pipelines utilisent 678 caractéristiques après one-hot encoding. La régression utilise `C=1`, `class_weight=balanced` et `max_iter=500`. La forêt utilise 200 arbres, `class_weight=balanced_subsample` et `n_jobs=1`.

**Décision :** conserver la régression logistique.

## 06. Benchmark API

Chaque série comprend cinq échauffements et 200 mesures par batch, répétée deux fois. Les batches sont 1, 4 et 16, avec concurrence 1 puis 4.

| Concurrence | Batch | API p50/p95/p99 | Requêtes/s | Instances/s | RSS serveur |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3,10 / 3,26–3,36 / 3,42–3,63 ms | 315 | 315 | 183,5–183,6 MiB |
| 1 | 16 | 3,21 / 3,32–3,35 / 3,37–3,85 ms | 305 | 4 878–4 890 | 183,6 MiB |
| 4 | 1 | 10,39–11,14 / 12,29–13,71 / 12,97–14,82 ms | 354–391 | 354–391 | 183,8 MiB |
| 4 | 16 | 10,75–11,08 / 13,03–13,11 / 13,48–14,25 ms | 365–375 | 5 837–6 003 | 183,8 MiB |

![Benchmark API](benchmark_latency_throughput.svg)

## 07. KPI et gates

| KPI | Cible | Résultat | Statut |
|---|---:|---:|---|
| Balanced accuracy déployée | ≥ 55 % | 53,62 % | NON ATTEINT |
| Latence API p95, C1/B1 | ≤ 20 ms | 3,26–3,36 ms | PASS |
| Débit HTTP, C1/B1 | ≥ 200 req/s | 314,74–315,65 req/s | PASS |
| Pic RSS serveur | ≤ 256 MiB | 183,53–183,58 MiB | PASS |
| Erreurs HTTP valides | ≤ 1 % | 0 % | PASS |

- G0 Cadrage : **PARTIEL**, les cibles ont été formalisées après une campagne exploratoire.
- G1 Baseline : **PASS**
- G2 Profiling : **PASS**
- G3 Variante : **PASS**
- G4 Déploiement/tests : **PASS**
- G5 Monitoring : **PASS**
- G6 Décision finale : **PARTIEL**, la décision existe mais les contributions individuelles doivent être finalisées.

## 08. Monitoring et reproductibilité

- `/health` : processus vivant
- `/health/ready` : données et modèle chargés
- `/metrics` : compteurs, erreurs HTTP 422 et latences p50/p95/p99
- Scénario contrôlé : cinq requêtes invalides, taux d'erreur 100 %, alerte déclenchée

```bash
python -m unittest discover -s tests -v
python -m compileall -q app scripts tests
BRAWL_DATA_PATH=results/brawlstars_ranked_season56_20k.csv \
  uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## 09. Conclusion

Le goulot principal est le traitement HTTP et l'ordonnancement sous concurrence. La forêt gagne 2,16 points d'accuracy sur ce split, mais son p50 est environ 5,2 fois plus lent et son pic RSS environ 3,4 fois plus élevé.

**Conclusion :** conserver la régression logistique pour son meilleur compromis qualité, latence, mémoire et simplicité.

**Limites :** 20 000 premières entrées du flux, pas un tirage global aléatoire ; un seul holdout sur une saison ; deux répétitions locales seulement ; mesures hors conteneur ; dérive du modèle non calculée.
