# Brawlédiction — Rapport de projet

**Noah Gogeon & Enzo Nguyen — ESEO**

**Référence du projet choisi : P10 - IA as a Service avec FastAPI**

**Dépôt public GitHub :** https://github.com/Noahgog/architecture-ia-P10-GOGEON-NGUYEN

Les deux étudiants ont réalisé le projet en binôme sur le PC de Noah. Les
contributions sont collectives : interface, API, modèle, expérimentations et
documentation, sans répartition individuelle distincte.

## 01. Produit

Brawlédiction prédit l'équipe gagnante d'un set Ranked à partir du mode, de la
carte et des six brawlers. Le client envoie `POST /predict`, FastAPI valide les
données, le pipeline encode les catégories, puis la régression logistique
renvoie l'équipe prédite, sa confiance et la latence.

Les scores Ranked affichés sont indicatifs et n'alimentent pas le modèle.

**Application locale :** <http://127.0.0.1:8001/>

![Interface Brawlédiction](interface-home.png)

## 02. Données et reproductibilité

- Dataset : EliF77/brawlstars-ranked, configuration `season56`
- Révision immuable : `413456f142b8e9a14d96da65ab9e51a0e25ea922`
- Échantillon de 20 000 entrées consommées après un mélange en streaming,
  tampon de 10 000 et seed 42; ce n'est pas un tirage global aléatoire.
- 19 863 lignes valides, 137 lignes ignorées; 6 modes, 24 cartes et
  108 brawlers
- 9 800 défaites et 10 063 victoires
- Séparation stratifiée 80/20, `random_state=42`
- 15 890 lignes d'entraînement et 3 973 lignes de test
- Paramètres et empreinte SHA-256 du CSV : [manifeste](../results/evidence/dataset_manifest.json)

## 03. Environnement

- macOS 27.0.1, Apple M5, 10 CPU logiques, 16 GiB de RAM
- Python 3.9.6
- FastAPI 0.115.6, scikit-learn 1.6.1, NumPy 2.0.2
- Datasets 3.2.0, Requests 2.32.3, psutil 6.1.1
- CPU uniquement, float64, aucun GPU/CUDA/FPGA
- Mesures sur loopback, hors conteneur
- Dockerfile fourni, mais image non construite ni testée car Docker n'était
  pas disponible sur le PC utilisé; l'exécution native couvre le scénario
  évalué

## 04. Baseline et solution retenue

| Modèle | Accuracy | Balanced accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Régression logistique déployée | 57,21 % | 57,23 % | 58,08 % | 55,89 % | 56,96 % | 59,72 % |
| Forêt aléatoire | 56,76 % | 56,76 % | 57,42 % | 56,73 % | 57,07 % | 58,07 % |
| Baseline majoritaire | 50,67 % | 50,00 % | 50,67 % | 100,00 % | 67,26 % | 50,00 % |

La baseline prédit toujours la classe majoritaire de l'entraînement. Sur ce
holdout, la régression dépasse de 7,23 points la balanced accuracy majoritaire
et atteint la cible de 55 %. La forêt n'améliore pas la qualité globale.

## 05. Comparaison des variantes

| Variante | Entraînement | Inférence p50/p95 | Débit | Pickle | Pic RSS |
|---|---:|---:|---:|---:|---:|
| Régression logistique | 0,0353 s | 0,8425 / 0,9850 ms | 1 147,72 préd./s | 12 995 octets | 178,38 MiB |
| Forêt aléatoire ×200 | 5,0625 s | 5,1160 / 5,3507 ms | 200,95 préd./s | 211 557 910 octets | 606,06 MiB |

Les deux pipelines utilisent 678 caractéristiques après one-hot encoding. La
régression utilise `C=1`, `class_weight=balanced` et `max_iter=500`. La forêt
utilise 200 arbres, `class_weight=balanced_subsample` et `n_jobs=1`. La forêt
a un p50 d'inférence environ 6,1 fois plus élevé et son artefact sérialisé est
environ 16 300 fois plus volumineux.

**Décision :** conserver la régression logistique, qui gagne aussi 0,47 point
de balanced accuracy sur ce split.

## 06. Benchmarks obligatoires

Cette campagne répond aux quatre mesures demandées dans le cahier de
validation. Les configurations sont exécutées avec cinq échauffements puis
200 requêtes chronométrées. Chaque configuration est répétée deux fois.

### 3. Mesurer la latence modèle seule

Le modèle est appelé directement dans le même processus que le benchmark,
sans réseau, sérialisation HTTP ni serveur. Les plages ci-dessous regroupent
les deux répétitions.

| Batch | p50 modèle | p95 modèle | p99 modèle |
|---:|---:|---:|---:|
| 1 | 0,5128–1,0024 ms | 0,5615–1,1019 ms | 0,6326–1,3058 ms |
| 4 | 0,5087–0,9938 ms | 0,5595–1,0595 ms | 0,6115–1,2219 ms |
| 16 | 0,5270–1,0342 ms | 0,5982–1,1323 ms | 0,6613–1,2892 ms |

La latence modèle reste inférieure à 1,1 ms au p95 dans toutes les tailles
de batch mesurées. Elle n'explique donc pas seule la latence observée sur le
service.

### 4. Mesurer la latence API

Chaque configuration comporte cinq échauffements et 200 requêtes mesurées;
les plages indiquent le minimum et le maximum des deux répétitions.

| Concurrence | Batch | API p50 / p95 / p99 | Requêtes/s | Instances/s | Pic RSS serveur |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1,691–3,185 / 1,885–3,573 / 2,052–4,122 ms | 304,7–572,0 | 304,7–572,0 | 162,0–183,6 MiB |
| 1 | 4 | 1,690–3,181 / 1,934–3,502 / 2,033–3,648 ms | 305,1–571,3 | 1 220,3–2 285,3 | 162,0–183,7 MiB |
| 1 | 16 | 1,752–3,305 / 1,964–3,611 / 2,100–3,914 ms | 294,1–553,8 | 4 705,8–8 860,8 | 162,0–183,7 MiB |
| 4 | 1 | 5,567–5,847 / 7,001–7,101 / 7,557–7,713 ms | 686,7–730,5 | 686,7–730,5 | 162,2–162,2 MiB |
| 4 | 4 | 5,411–5,614 / 6,511–6,771 / 6,812–7,244 ms | 733,7–754,9 | 2 934,6–3 019,4 | 162,2–162,3 MiB |
| 4 | 16 | 5,103–5,494 / 6,895–6,995 / 7,669–18,524 ms | 706,9–761,6 | 11 310,1–12 185,5 | 162,2–163,6 MiB |

### 5. Tester plusieurs requêtes successives et concurrentes

- **Succession :** concurrence 1, 200 requêtes HTTP consécutives par
  répétition.
- **Concurrence :** concurrence 4, 200 requêtes réparties sur quatre appels
  simultanés par répétition.
- **Répétabilité :** deux répétitions par combinaison de batch et de
  concurrence; les écarts sont conservés dans les plages plutôt que masqués
  par une moyenne.

La concurrence augmente le débit, mais aussi la latence médiane et l'usage
CPU; celui-ci atteint 94,6–96,7 % à concurrence 4, batch 16. Le p99 maximal
de 18,524 ms apparaît en C4/B16; le KPI p95 C1/B1 ne couvre pas cette
configuration, qui reste donc à surveiller sous charge.

### 6. Comparer batch et requête unitaire

La requête unitaire est le batch 1. Le batch 16 traite 16 instances par
requête HTTP; la comparaison porte donc sur les instances/s autant que sur
les requêtes/s.

| Concurrence | Requête unitaire | Batch 16 | Gain instances/s |
|---:|---:|---:|---:|
| 1 | 304,7–572,0 instances/s | 4 705,8–8 860,8 instances/s | environ 15–16× |
| 4 | 686,7–730,5 instances/s | 11 310,1–12 185,5 instances/s | environ 16–17× |

Le batch augmente nettement le throughput d'instances, mais ne réduit pas
automatiquement la latence p50. À concurrence 4, le batch 16 améliore surtout
le débit tandis que le p99 peut devenir plus dispersé.

![Benchmark API](benchmark_latency_throughput.svg)

## 07. KPI et gates

| KPI | Cible de pilotage* | Résultat | Statut |
|---|---:|---:|---|
| Balanced accuracy du modèle déployé | ≥ 55 % | 57,23 % | PASS |
| Latence API p95, C1/B1 | ≤ 20 ms | 1,88–3,57 ms | PASS |
| Débit HTTP, C1/B1 | ≥ 200 req/s | 304,67–572,02 req/s | PASS |
| Pic RSS serveur, C1/B1 | ≤ 256 MiB | 161,98–183,64 MiB | PASS |
| Erreurs HTTP sur requêtes valides | ≤ 1 % | 0 % sur 200 requêtes par répétition | PASS |

*Cibles formalisées après la première campagne exploratoire; elles ne sont
pas présentées comme préenregistrées.

- G0 Cadrage : **PARTIEL**, les cibles ont été formalisées après une campagne.
- G1 Baseline : **PASS**
- G2 Profiling : **PASS**
- G3 Variante : **PASS**
- G4 Déploiement/tests : **PASS**
- G5 Monitoring : **PASS**
- G6 Décision finale : **PASS**, comparaison, KPI et choix d'architecture
  sont consignés.

## 08. Monitoring et reproductibilité

- `/health` : processus vivant
- `/health/ready` : données et modèle chargés
- `/metrics` : compteurs, erreurs HTTP 422 et latences p50/p95/p99
- Scénario contrôlé : cinq requêtes invalides, taux d'erreur 100 %, alerte
  déclenchée; [preuve](../results/evidence/monitoring_smoke.json)

Préparer exactement le jeu évalué :

```bash
python -m scripts.prepare_brawl_data --limit 20000 \
  --shuffle-buffer-size 10000 --seed 42 \
  --revision 413456f142b8e9a14d96da65ab9e51a0e25ea922 \
  --output results/brawlstars_ranked_season56_20k.csv \
  --metadata-output results/evidence/dataset_manifest.json
```

Puis lancer les vérifications et l'application :

```bash
python -m unittest discover -s tests -v
python -m compileall -q app src scripts tests
BRAWL_DATA_PATH=results/brawlstars_ranked_season56_20k.csv \
  uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Le Dockerfile est fourni, mais aucune image n'a été construite ni testée faute
de Docker sur le PC utilisé. Le benchmark documenté est réalisé hors conteneur;
le guide du projet n'exige pas de Docker pour reproduire les mesures.

## 09. Livrables

| Livrable | Preuve dans le dépôt |
|---|---|
| Code API | [`app/main.py`](../app/main.py) : FastAPI, validation, endpoints, métriques |
| Notebook/script de charge | [`scripts/benchmark.py`](../scripts/benchmark.py) : modèle seul, API, concurrence, batch, CPU/RSS |
| Tableau de mesures | [`results/evidence/`](../results/evidence/) : CSV des répétitions C1/C4 et B1/B4/B16 |
| Schéma d'architecture | [`docs/architecture.md`](architecture.md) : flux logique, matériel et cible de déploiement |

Les commandes de reproduction et les résultats bruts sont conservés dans le
dépôt. Les tableaux de mesures restent séparés du rapport afin de préserver
les valeurs non arrondies et les métadonnées de campagne.

## 10. Conclusion

### Quel est le principal goulot d'étranglement observé ?

Le modèle seul n'est pas le goulot principal : son p50 reste à
0,5087–1,0342 ms selon le batch. Le coût HTTP, l'ordonnancement et la queue
augmentent la latence API, surtout sous concurrence. À C4/B16, le CPU serveur
atteint 94,6–96,7 % et le p99 monte à 18,524 ms; le facteur limitant devient
donc le CPU et la contention du processus, pas le calcul de régression.

### Quel compromis accuracy / latence / mémoire / throughput avez-vous retenu ?

La régression logistique est retenue avec 57,23 % de balanced accuracy.
Elle garde un p50 modèle de 0,5087–1,0342 ms, un p95 API C1/B1 de
1,8848–3,5731 ms, un RSS serveur de 161,98–183,64 MiB et un débit C1/B1 de
304,7–572,0 req/s. À C4/B16, le débit atteint 11 310–12 186 instances/s.
Ce choix privilégie une bonne qualité stable, une faible mémoire et un
throughput élevé plutôt qu'une complexité prédictive supplémentaire.

### Pourquoi votre architecture est-elle préférable à l'alternative testée ?

La forêt aléatoire est moins précise sur ce split : 56,76 % de balanced
accuracy contre 57,23 %. Son p50 modèle est environ 6,1 fois plus élevé,
son pickle est environ 16 300 fois plus volumineux et son pic RSS est plus
élevé. La régression offre donc une meilleure qualité mesurée, une latence
plus faible, une empreinte mémoire nettement réduite et un déploiement plus
simple. L'architecture FastAPI CPU est préférable pour ce prototype, sans
GPU ni infrastructure cloud payante.

### Quelles métriques faudrait-il monitorer après déploiement ?

Il faut suivre la latence API p50/p95/p99, le throughput requêtes/s et
instances/s, les erreurs HTTP 422/5xx, le CPU et la RSS du processus, ainsi
que la concurrence active et la longueur de queue. Pour la qualité, il faut
monitorer la distribution des entrées, les taux de prédiction par classe,
la dérive du modèle et, dès que des labels arrivent, l'accuracy et la balanced
accuracy. `/health/ready` et les compteurs `/metrics` doivent rester associés
à des alertes sur les seuils de latence, d'erreur et de saturation.

### Quelle serait votre prochaine amélioration si vous aviez plus de temps ?

La prochaine amélioration serait de tester un batching dynamique avec
plusieurs workers Uvicorn sur une image Docker, puis de recalibrer les
seuils de batch et de concurrence sur le matériel de production. Cela permettrait
de confirmer si la contention CPU peut être répartie sans dégrader le p99.

**Décision finale :** conserver la régression logistique, les entrées
mode/carte/brawlers et l'API FastAPI CPU. C'est le meilleur compromis mesuré
pour ce prototype et ce jeu de données.

**Limites :** échantillon de 20 000 éléments obtenu par mélange borné, et non
tirage global; un seul holdout sur une saison; deux répétitions locales
seulement; mesures hors conteneur sur Apple M5; dérive du modèle non calculée.
