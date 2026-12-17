# Brawlédiction — P10, IA as a Service avec FastAPI

**Dépôt public du projet :** https://github.com/Noahgog/architecture-ia-P10-GOGEON-NGUYEN

Projet final ESEO Architectures de l'IA · 2026–2027 · remise Moodle avant le
10 janvier 2027 à 23h59. Ce dépôt étudie le compromis entre qualité
prédictive, latence, débit, mémoire et simplicité d'un service de prédiction
pour les matchs classés de Brawl Stars.

## Équipe et contributions

| Étudiant·e | Contribution |
|---|---|
| Noah Gogeon | Travail réalisé en binôme avec Enzo : interface, API, modèle, évaluations et livrables. |
| Enzo Nguyen | Travail réalisé en binôme avec Noah : interface, API, modèle, évaluations et livrables. |

**Référence du projet choisi :** P10 - IA as a Service avec FastAPI. Le projet
garde son titre **Brawlédiction**. Les deux étudiants ont travaillé ensemble
sur le PC de Noah, sans répartition individuelle distincte des tâches.
Pour la remise, transmettre le SHA exact de la branche soumise avec
`git rev-parse HEAD`.

## Cahier des charges

- **Utilisateur :** joueur souhaitant comparer deux compositions pour un match
  Ranked.
- **Entrées :** mode, carte et trois brawlers par équipe.
- **Sorties :** équipe prédite gagnante et score de confiance du modèle.
- **Hors périmètre :** les scores Ranked des joueurs sont indicatifs et ne
  participent pas à la prédiction; aucune garantie de résultat en jeu.
- **Contraintes :** API locale FastAPI, CPU uniquement, données catégorielles,
  prédiction reproductible à partir d'une révision de dataset épinglée.

Les seuils KPI ci-dessous ont été formalisés le 16 décembre 2026, après une
première campagne de mesures. Ils ne sont donc pas des objectifs préenregistrés :
le gate G0 reste **PARTIEL** au regard du guide ESEO. Les prochaines campagnes
devront conserver ces cibles ou justifier explicitement toute modification.

## Architecture

```mermaid
flowchart LR
    D[(CSV Ranked 20k<br/>SHA-256 épinglé)] -->|scripts/train_model.py| ART[(artifacts/model.joblib<br/>17 Kio + métadonnées)]
    C[Client / benchmark] --> A[FastAPI /predict]
    A --> P[Validation Pydantic]
    ART -.->|chargé au démarrage<br/>empreinte vérifiée| M[Pipeline OneHot + LogisticRegression]
    P --> M
    M --> Q[Postprocessing]
    Q --> R[JSON + en-tête x-server-time-ms]
```

Le [schéma logiciel et matériel](docs/architecture.md) précise les frontières
de mesure, le CPU/RAM utilisés et les choix Edge/Cloud/FPGA.
## Démarrage rapide

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --port 8001
```

Puis ouvrir `http://127.0.0.1:8001/` pour utiliser le formulaire interactif,
ou `http://127.0.0.1:8001/docs` pour tester directement les endpoints.
L'API charge l'artefact versionné `artifacts/model.joblib` : aucun
téléchargement de données n'est nécessaire pour la démonstration.

Les endpoints de santé sont séparés : `/health` vérifie que le processus est
vivant, tandis que `/health/ready` vérifie que le modèle est chargé et indique
sa source. `GET /model/info` expose la provenance du modèle servi : source
(`artifact` ou `trained_at_startup`), nombre de lignes d'entraînement,
SHA-256 des données et de l'artefact, taille, temps de chargement et PID du
processus serveur.

## Artefact du modèle

Le modèle déployé est entraîné une fois, hors ligne, puis sérialisé :

```powershell
python -m scripts.train_model --data results/brawlstars_ranked_season56_20k.csv
```

Le script entraîne la régression logistique sur la partie entraînement du
même split stratifié 80/20 (`random_state=42`) que l'évaluation : le modèle
servi est donc exactement celui dont la qualité est mesurée sur le holdout.
Il écrit [`artifacts/model.joblib`](artifacts/model.joblib) (17 473 octets,
678 caractéristiques, float64) et
[`artifacts/model_metadata.json`](artifacts/model_metadata.json) :
SHA-256 des données et de l'artefact, qualité holdout, versions des
bibliothèques. Au démarrage, l'API recalcule l'empreinte de l'artefact et
refuse de le charger si elle ne correspond pas aux métadonnées (joblib/pickle
peut exécuter du code au chargement).

| Démarrage du modèle (médiane de 7 essais) | Temps |
|---|---:|
| Chargement de l'artefact joblib | 2,6 ms |
| Réentraînement au démarrage sur 19 863 lignes (ancien comportement) | 235 ms |

Définir `BRAWL_DATA_PATH` force l'ancien comportement (réentraînement depuis
ce CSV), utile pour expérimenter ; `BRAWL_MODEL_PATH` choisit un autre
artefact.

Les métriques cumulées du processus sont disponibles sur `GET /metrics` :

- nombre de requêtes `/predict` ;
- nombre d'erreurs de prédiction, y compris les validations HTTP 422 ;
- latence totale et moyenne du modèle ;
- latences p50, p95 et p99 des 1 000 dernières prédictions réussies au maximum.
  Cette fenêtre bornée fournit une indication opérationnelle sans faire
  croître la mémoire au fil du temps ;
- indicateur de dérive : nombre de valeurs catégorielles reçues, nombre de
  cartes ou de brawlers **inconnus du modèle** (ignorés en silence par le
  one-hot), nombre de matchs touchés et `unknown_category_rate`.

Pour un journal CSV d'une ligne par requête `/predict` (horodatage, PID du
worker, statut HTTP, taille du batch, latence du modèle, temps serveur,
catégories inconnues), définir `BRAWL_REQUEST_LOG` :

```powershell
$env:BRAWL_REQUEST_LOG = "results/requests.csv"; uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Préparer les données Brawl Stars

Le dépôt contient un petit échantillon de démarrage pour lancer l'API sans
télécharger plusieurs millions de lignes. Pour préparer un échantillon réel
depuis [EliF77/brawlstars-ranked](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
lancer :

```powershell
python -m scripts.prepare_brawl_data `
  --limit 20000 `
  --shuffle-buffer-size 10000 `
  --seed 42 `
  --output results/brawlstars_ranked_season56_20k.csv `
  --revision 413456f142b8e9a14d96da65ab9e51a0e25ea922 `
  --metadata-output results/evidence/dataset_manifest.json
```

La révision par défaut du dataset est épinglée et peut être remplacée avec
`--revision`. Le CSV est généré sous `results/` pour ne pas écraser
l'échantillon pédagogique versionné. L'échantillon est lu en streaming après
un mélange borné et reproductible (`buffer_size=10000`, `seed=42`); ce n'est
pas un tirage aléatoire global de tout le dataset. Le manifeste enregistre les
paramètres, les classes, les lignes retenues et le SHA-256 du CSV.
`BRAWL_DATA_PATH` permet de sélectionner ce fichier pour l'API ou le benchmark.
Le manifeste de l'évaluation livrée est disponible dans
[`results/evidence/dataset_manifest.json`](results/evidence/dataset_manifest.json).

## Évaluer la qualité du modèle

Après avoir préparé le CSV, lancer une évaluation hors ligne avec une
séparation stratifiée entraînement/test :

```powershell
python -m scripts.evaluate_model --data results/brawlstars_ranked_season56_20k.csv --test-size 0.2 --random-state 42 --output results/evaluation.json
```

Le rapport JSON comprend ces métriques pour le modèle actuel (régression
logistique), une forêt aléatoire et une baseline majoritaire (toujours prédire
le résultat le plus fréquent dans les données d'entraînement). Il expose aussi
les écarts entre les méthodes sur les mêmes exemples de test stratifiés. Le jeu
de démarrage versionné est uniquement pédagogique ; ses métriques ne
représentent pas la qualité du modèle sur des matchs réels.

Comparer séparément qualité, temps d'entraînement, latence, débit, taille
sérialisée et pic RSS de chaque variante (même split, cinq échauffements et
200 prédictions unitaires chronométrées) :

```powershell
python -m scripts.compare_models --model logistic --data results/brawlstars_ranked_season56_20k.csv --test-size 0.2 --random-state 42
python -m scripts.compare_models --model random_forest --data results/brawlstars_ranked_season56_20k.csv --test-size 0.2 --random-state 42
```

Ce pickle sert uniquement à comparer la taille des deux pipelines ; l'API
sert l'artefact produit par `scripts.train_model` (voir ci-dessus).

## Exemple de requête

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8001/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"instances":[{"mode":"brawlBall","map":"Sneaky Fields","team_1_brawlers":["shelly","colt","nita"],"team_2_brawlers":["el primo","poco","rosa"]}]}'
```

Exemple de réponse observée avec l'artefact déployé (la latence varie selon
la machine ; l'en-tête `x-server-time-ms` donne le temps total passé dans
l'application) :

```json
{"predictions":[{"label":1,"confidence":0.5815}],"model_latency_ms":7.38}
```

`label: 1` désigne l'équipe 1. La confiance n'est pas calibrée et ne constitue
pas une probabilité garantie de victoire.

Le formulaire répartit les 24 cartes de référence selon le mode sélectionné,
affiche un portrait pour chaque brawler et demande le score Ranked de chaque
joueur. Il calcule la moyenne de chaque équipe et affiche le badge du rang
(Bronze, Argent, Or, Diamant, Mythique, Légendaire, Masters ou Pro). Le score
Ranked moyen est fourni à titre indicatif et ne participe pas à la prédiction,
qui utilise le mode, la carte et les six choix de brawlers.

## Benchmark

### Campagne complète en une commande

```powershell
python -m scripts.run_campaign --output-dir results/evidence/benchmark_<date> --figure docs/benchmark_overhead.svg
```

Le script démarre l'API (un worker Uvicorn, artefact versionné), attend
`/health/ready`, exécute 5 répétitions entrelacées des concurrences 1 et 4
(C1 r1, C4 r1, C1 r2…) pour les batches 1, 4 et 16, agrège les répétitions
dans `summary.csv`, trace la figure puis arrête l'API. Les métadonnées
consignent l'état d'alimentation; les résultats doivent être comparés dans
l'état réellement visé par le déploiement.

### Benchmark manuel

Avec l'API démarrée dans un autre terminal :

```powershell
python -m scripts.benchmark --url http://127.0.0.1:8001/predict --requests 200 --batch-sizes 1,4,16 --concurrency 1
```

Chaque configuration comprend cinq échauffements puis `--requests` mesures
(30 au minimum). Le PID du serveur est lu automatiquement dans `/model/info`
quand l'API est locale : sous Windows, le `python.exe` d'un venv n'est qu'un
lanceur, et mesurer son PID donnait un CPU serveur nul.

**Garde-fou :** avant de mesurer, le benchmark compare le modèle servi
(`/model/info`) au modèle qu'il charge lui-même. Il refuse de continuer si
les deux diffèrent, ou si le modèle servi a été entraîné sur moins de
1 000 lignes (échantillon de démonstration), sauf avec `--allow-sample-data`.
Ce garde-fou corrige l'erreur de la campagne du 16/12, archivée dans
[`results/evidence/archive_demo_2026-12-16/`](results/evidence/archive_demo_2026-12-16/).

### Variante multi-workers

```powershell
python -m scripts.run_campaign --output-dir results/evidence/benchmark_<date>_workers/w2 --workers 2 --concurrency 1,4,8 --batch-sizes 1,16
python -m scripts.compare_workers --input-dir results/evidence/benchmark_<date>_workers --figure docs/benchmark_workers.svg
```

Avec `--workers`, le CPU et le RSS du serveur sont additionnés sur tout son
arbre de processus. Sur le PC Intel, 2 ou 4 workers réduisent l'overhead
framework sous charge mais n'augmentent le débit que de 0 à 43 %, pour une
mémoire multipliée par 2 à 4 (383 et 731 MiB, au-delà de la cible de
256 MiB) : nous gardons 1 worker. Le détail est dans le
[rapport](docs/rapport.md#variante-multi-workers-intel-windows-secteur).

![Effet du nombre de workers Uvicorn](docs/benchmark_workers.svg)

### Ce qui est mesuré

Pour chaque requête, trois temps sont relevés et conservés dans
`*_raw.csv` :

| Temps | Source | Périmètre |
|---|---|---|
| `api_ms` | chronomètre client | bout-en-bout : connexion TCP locale, envoi, serveur, réception |
| `server_ms` | en-tête `x-server-time-ms` | application ASGI : lecture du corps, validation Pydantic, thread pool, inférence, sérialisation JSON |
| `server_model_ms` | champ `model_latency_ms` | `predict_proba` seul, dans le serveur |

On en déduit l'**overhead du service** = `api_ms − server_model_ms`,
décomposé en overhead framework (`server_ms − server_model_ms`) et overhead
transport/client (`api_ms − server_ms`). Le benchmark mesure aussi la
latence du modèle seul hors serveur, le débit en requêtes/s et en
instances/s, le taux d'erreur, le CPU et le RSS (moyen et pic échantillonné
toutes les 5 ms) du client et du serveur. Le CPU de processus est exprimé en
pourcentage d'un cœur logique. Les métadonnées JSON enregistrent le commit
git, le CPU, la RAM, l'état d'alimentation, les versions et la provenance des
deux modèles.

La latence API est par requête HTTP, même lorsqu'elle contient plusieurs
instances ; le débit d'instances/s multiplie le débit de requêtes par la
taille du batch pour éviter de confondre ces deux mesures.

La campagne API de référence est maintenant celle de l'Apple M5 sur secteur :
elle atteint les deux cibles C1/B1 et correspond à la machine de développement
et de démonstration. La campagne Intel Windows sur secteur est conservée comme
comparaison inter-plateformes; les campagnes sur batterie permettent d'examiner
l'effet de l'alimentation sur chaque machine. Toutes les preuves sont séparées :
[Apple M5 secteur](results/evidence/benchmark_2026-12-17_mac_secteur/),
[Intel Windows secteur](results/evidence/benchmark_2026-12-17_secteur/),
[Apple M5 batterie](results/evidence/benchmark_2026-12-17_mac_batterie/) et
[Intel Windows batterie](results/evidence/benchmark_2026-12-17_batterie/).
Le protocole, les tableaux et la conclusion sont dans
[`docs/rapport.md`](docs/rapport.md).

![Décomposition de la latence /predict sur Apple M5, secteur](docs/benchmark_overhead_mac.svg)

Même décomposition sur l'Intel Windows : [secteur](docs/benchmark_overhead.svg),
[batterie](docs/benchmark_overhead_batterie.svg) ; Apple M5 sur batterie :
[figure](docs/benchmark_overhead_mac_batterie.svg).

## KPI et gates ESEO

Campagnes API du 17/12/2026 : Apple M5 et Intel Core Ultra 7 155H, toutes deux
sur secteur, avec 5 répétitions × 200 requêtes par configuration. Les valeurs
sont les médianes des 5 répétitions, avec [min–max] entre répétitions.

| KPI | Cible* | [Apple M5, secteur (référence)](results/evidence/benchmark_2026-12-17_mac_secteur/summary.csv) | [Intel Windows, secteur (comparaison)](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
|---|---:|---|---|
| Balanced accuracy sur split stratifié 80/20 | ≥ 55 % | [57,23 % — **Atteint**](results/evidence/evaluation_season56_20k.json) | [57,23 % — **Atteint**](results/evidence/evaluation_season56_20k.json) |
| Latence API p95, batch 1, concurrence 1 | ≤ 20 ms | 2,03 ms — **Atteint** | 32,75 ms — **Non atteint** |
| Débit HTTP, batch 1, concurrence 1 | ≥ 200 req/s | 557 req/s — **Atteint** | 59 req/s — **Non atteint** |
| Pic RSS API, C1/B1 | ≤ 256 MiB | 172,86 MiB — **Atteint** | 182,91 MiB — **Atteint** |
| Erreurs HTTP sur requêtes valides | ≤ 1 % | 0 % — **Atteint** | 0 % — **Atteint** |
| Overhead du service, C1/B1 (indicateur P10) | — | 0,85 ms (49,43 %) | 6,89 ms (68,91 %) |
| Débit HTTP, batch 1, concurrence 4 (indicateur) | — | 776 req/s | 258 req/s |
| Taille de l'artefact (indicateur) | — | [17 473 octets](artifacts/model_metadata.json) | [17 473 octets](artifacts/model_metadata.json) |

**Queue de latence et effet de l'alimentation.** Calcul sur les
`*_raw.csv` des quatre campagnes, avec le seuil strict
`api_ms − server_ms > 15 ms` :

| Mesure (B1) | Intel secteur | Intel batterie | Apple M5 secteur | Apple M5 batterie |
|---|---:|---:|---:|---:|
| Part lente C1 | 45,50 % (455/1 000) | 38,80 % (388/1 000) | 0 % (0/1 000) | 0 % (0/1 000) |
| Part lente C4 | 31,20 % (312/1 000) | 28,70 % (287/1 000) | 0 % (0/1 000) | 0 % (0/1 000) |

Sur l'ensemble des batchs, les parts lentes C1/C4 sont respectivement
42,53 %/28,80 % pour Intel secteur, 34,67 %/30,37 % pour Intel batterie,
0 %/0 % pour Apple M5 batterie et 0 %/0,03 % pour Apple M5 secteur. Les
preuves brutes sont dans les `*_raw.csv` des quatre campagnes et l'analyse
détaillée dans le [rapport](docs/rapport.md).

*Cibles formalisées le 16/12/2026 après une première campagne ; elles ne sont
pas présentées comme préenregistrées, ce qui laisse G0 partiel. Elles n'ont
pas été modifiées après les campagnes corrigées du 17/12. Les « Atteint » de
latence et de débit affichés le 16/12 provenaient du modèle de démonstration
de 12 lignes (voir l'[archive](results/evidence/archive_demo_2026-12-16/)).
Sur l'artefact représentatif, l'Apple M5 secteur atteint les cibles C1/B1 et
sert de référence pour le prototype; l'Intel secteur ne les atteint pas.
L'analyse est dans le
[rapport](docs/rapport.md#06-benchmarks-obligatoires).

| Gate | Statut | Preuve principale |
|---|---|---|
| G0 · Cadrage et cibles | **PARTIEL** | Cahier des charges et KPI ci-dessus ; cibles non datées avant la première campagne. |
| G1 · Baseline | **PASS** | [Dataset, split et métriques](docs/rapport.md), [artefact et provenance](artifacts/model_metadata.json). |
| G2 · Profiling | **PASS** | [Script](scripts/benchmark.py), [mesures brutes par requête](results/evidence/benchmark_2026-12-17_secteur/), décomposition de l'overhead et analyse du goulot dans le [rapport](docs/rapport.md). |
| G3 · Variante et compromis | **PASS** | [Logistique vs forêt](docs/rapport.md), batch 1/4/16, concurrence 1/4/8, secteur vs batterie, [1/2/4 workers](results/evidence/benchmark_2026-12-17_workers/workers_comparison.csv). |
| G4 · Déploiement et tests | **PASS** | API FastAPI servant un artefact vérifié, [exemple](#exemple-de-requête), Dockerfile, [tests nominal/422](tests/test_home.py). |
| G5 · Monitoring | **PASS** | `/metrics`, `/model/info`, journal par requête, [anomalie contrôlée](results/evidence/monitoring_smoke.json) (seuil 1 %) et [dérive simulée](results/evidence/drift_smoke.json) (seuil 2 % de catégories inconnues), avec action recommandée. |
| G6 · Décision finale | **PASS** | [Conclusion d'ingénierie](docs/rapport.md), tableau KPI final avec cibles non atteintes analysées. |

**Limite Docker :** le Dockerfile est fourni, mais l'image n'a pas été
construite ni testée, Docker n'étant pas disponible sur le PC utilisé. Le
projet et les mesures ont été vérifiés en exécution native; le guide n'impose
pas de conteneur.

## Reproductibilité

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app src scripts tests
```

Le dataset d'évaluation n'est pas versionné : le préparer avec la commande
ci-dessus, qui épingle la révision Hugging Face, le seed et le tampon de
mélange. Le 17/12/2026, ce CSV a été régénéré sur une seconde machine
(Windows) avec un SHA-256 identique à celui du
[manifeste](results/evidence/dataset_manifest.json), et le réentraînement y
redonne exactement la même balanced accuracy (57,23 %). Le manifeste, les
CSV/JSON de mesures et les scripts sont conservés dans le dépôt ; la campagne
est donc reproductible sans archiver le dataset téléchargé.

Le scénario G5 envoie volontairement cinq requêtes invalides; l'exécuter
uniquement sur une instance locale de test, jamais contre un service utilisateur :

```powershell
python -m scripts.monitoring_smoke --base-url http://127.0.0.1:8001 --output results/evidence/monitoring_smoke.json
```

L'alerte se déclenche si le taux d'erreur du scénario dépasse 1 %. Action :
investiguer le schéma/payload client et suspendre un déploiement si le seuil
persiste.

Le scénario de dérive simulée envoie 500 matchs du jeu de test, puis les
mêmes matchs dont une part reçoit un brawler ou une carte inventés. L'API
répond toujours HTTP 200 : seul le taux de catégories inconnues révèle la
dérive (0 % puis 3,35 %, seuil 2 %). Il nécessite le CSV de 20 000 lignes :

```powershell
python -m scripts.drift_smoke --base-url http://127.0.0.1:8001 --output results/evidence/drift_smoke.json
```

Action recommandée : repérer les catégories inconnues dans le journal,
collecter des matchs récents labellisés, réentraîner l'artefact et vérifier
sa balanced accuracy avant de le déployer.

## Structure

```text
app/
  main.py          API FastAPI et interface
  static/          assets du formulaire
artifacts/
  model.joblib     modèle déployé (Pipeline scikit-learn)
  model_metadata.json provenance, empreintes et qualité holdout
configs/
  model_config.json paramètres baseline, variante et random_state
scripts/
  train_model.py   entraîne et sérialise l'artefact déployé
  benchmark.py     charge, décomposition de l'overhead modèle/API
  run_campaign.py  campagne complète en une commande
  summarize_benchmarks.py synthèse des répétitions et figure
  evaluate_model.py évaluation stratifiée hors ligne du modèle
  compare_models.py comparaison qualité/latence/taille/mémoire
  monitoring_smoke.py scénario d'anomalie contrôlée
  drift_smoke.py   scénario de dérive simulée (catégories inconnues)
  compare_workers.py comparaison 1/2/4 workers et figure
  prepare_brawl_data.py prépare un échantillon Hugging Face
  process_metrics.py échantillonnage du RSS de pointe
src/
  __init__.py      package source
  brawl_model.py   modèle et pipeline Brawl Stars
  model.py         baseline historique Iris
data/
  brawlstars_ranked_sample.csv échantillon minimal de démarrage
documents/
  ArchIA_Guide_Projet_Final_ESEO.pdf guide pédagogique de référence
docs/
  architecture.md  schémas logique et matériel
  rapport.md       rapport expérimental et décision
  rapport.pdf      version paginée, imprimée depuis rapport.html
results/evidence/  mesures brutes, KPI et scénario de monitoring
examples/
  entrées de démonstration autorisées et exemples de requêtes
```

## Limites de la base

Le CSV versionné dans `data/` est un échantillon pédagogique minimal, utilisé
seulement par les tests ; le benchmark refuse de mesurer un modèle entraîné
dessus. La qualité et la comparaison logistique/forêt ont été mesurées sur
Apple M5 (16/12). Les campagnes API sur secteur et sur batterie des deux
machines ont été réalisées le 17/12 : l'Apple M5 secteur est la référence et
le portable Windows secteur la comparaison inter-plateformes. Ce sont des
mesures locales, pas une promesse de SLA. Les résultats secteur sont comparés
à alimentation identique, mais ne permettent pas d'isoler l'effet du matériel
ou de l'OS. L'échantillon
provient de 20 000 entrées du flux après un mélange borné, et l'évaluation
est un seul holdout ; la généralisation à d'autres saisons reste à tester.

Le guide complet est disponible dans
[`documents/ArchIA_Guide_Projet_Final_ESEO.pdf`](documents/ArchIA_Guide_Projet_Final_ESEO.pdf).
Il complète le [guide commun](documents/00_Guide_Commun_16_Projets.pdf) et le
[sujet P10](<documents/P10_IA as a Service avec FastAPI.pdf>).
Sources de données : [EliF77/brawlstars-ranked](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
carte déclarant la licence MIT à la révision utilisée. Les noms, marques,
badges et portraits Brawl Stars restent la propriété de leurs ayants droit;
les images externes sont créditées dans l'interface. **Aide IA :**
Copilot a contribué à l'analyse des consignes, au code de mesure et à la
rédaction. Claude (Anthropic) a contribué le 17/12/2026 à l'audit du dépôt, à
la détection de l'erreur de jeu de données des benchmarks, à l'artefact, à la
décomposition de l'overhead et à la mise à jour de la documentation. Les
scripts ont été exécutés localement et les limites des expériences sont
explicitées.
