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
  croître la mémoire au fil du temps.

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
dans `summary.csv`, trace la figure puis arrête l'API. Il signale si la
machine est sur batterie, ce qui ralentit le CPU d'un portable.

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

Les résultats de la campagne de référence (sur secteur) sont dans
[`results/evidence/benchmark_2026-12-17_secteur/`](results/evidence/benchmark_2026-12-17_secteur/)
([synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv)). Une
campagne identique sur batterie, sur la même machine, sert de comparaison :
[`benchmark_2026-12-17_batterie/`](results/evidence/benchmark_2026-12-17_batterie/).
Une campagne complémentaire a été mesurée sur Apple M5, mais sur batterie
(98 % au début) : ses résultats sont conservés séparément dans
[`benchmark_2026-12-17_mac/`](results/evidence/benchmark_2026-12-17_mac/).
Elle n'est pas assimilée à une référence Mac sur secteur.
Le protocole, les tableaux et la conclusion sont dans
[`docs/rapport.md`](docs/rapport.md).

![Décomposition de la latence /predict](docs/benchmark_overhead.svg)

## KPI et gates ESEO

Campagne API de référence du 17/12/2026 : Intel Core Ultra 7 155H,
Windows 11, sur secteur, 5 répétitions × 200 requêtes par configuration. Les
valeurs sont la médiane des 5 répétitions, avec [min–max] entre répétitions.

| KPI | Cible de pilotage* | Résultat observé | Type | Statut | Preuve |
|---|---:|---:|---|---|---|
| Balanced accuracy sur split stratifié 80/20 | ≥ 55 % | Logistic 57,23 % ; forêt 56,76 % | mesuré | Atteint par le modèle déployé | [Évaluation](results/evidence/evaluation_season56_20k.json), [artefact](artifacts/model_metadata.json) |
| Latence API p95, batch 1, concurrence 1 | ≤ 20 ms | 32,8 ms [31,7–33,2] | mesuré | **Non atteint** | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
| Débit HTTP, batch 1, concurrence 1 | ≥ 200 req/s | 59 req/s [45–67] | mesuré | **Non atteint** | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
| Pic RSS du processus API | ≤ 256 MiB | ≤ 185 MiB (toutes configurations) | mesuré (échantillonné à 5 ms) | Atteint | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
| Erreurs HTTP sur requêtes valides | ≤ 1 % | 0 % sur 6 000 requêtes | mesuré | Atteint | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv), [monitoring](results/evidence/monitoring_smoke.json) |
| Overhead du service, C1/B1 (indicateur P10) | — | 6,9 ms autour d'une inférence de 3,4 ms, soit 69 % de la latence | mesuré | Indicateur | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
| Débit HTTP, batch 1, concurrence 4 (indicateur) | — | 258 req/s [199–270] | mesuré | Indicateur | [Synthèse](results/evidence/benchmark_2026-12-17_secteur/summary.csv) |
| Taille de l'artefact (indicateur) | — | 17 473 octets (joblib, float64) | mesuré | Indicateur | [Métadonnées](artifacts/model_metadata.json) |

**Résultats Mac complémentaires — Apple M5 sur batterie, même modèle et même
protocole** (5 répétitions × 200 requêtes; ne pas confondre avec la référence
Windows sur secteur) :

| KPI C1/B1 | Cible | Intel Windows, secteur | Apple M5, batterie |
|---|---:|---:|---:|
| Latence API p95 | ≤ 20 ms | 32,8 ms — non atteint | 2,136 ms — atteint sur batterie |
| Débit HTTP | ≥ 200 req/s | 59,2 req/s — non atteint | 552,7 req/s — atteint sur batterie |
| Overhead du service (part de latence) | indicateur | 6,893 ms (68,91 %) | 0,853 ms (50,18 %) |
| Requêtes avec `api_ms − server_ms > 15 ms` | indicateur | 45,5 % (455/1 000) | 0 % (0/1 000) |

Les brutes Mac ne montrent aucune queue supérieure à 15 ms sur 6 000
requêtes; sur Windows secteur, cette part atteint 42,5 % en C1 et 28,8 % en
C4 (tous batches). Une campagne Mac sur secteur reste à réaliser avant de
comparer les plateformes à alimentation identique. Les mesures détaillées
sont dans [la synthèse Mac](results/evidence/benchmark_2026-12-17_mac/summary.csv)
et le [rapport](docs/rapport.md).

*Cibles formalisées le 16/12/2026 après une première campagne ; elles ne sont
pas présentées comme préenregistrées, ce qui laisse G0 partiel. Elles n'ont
pas été modifiées après la campagne corrigée du 17/12. Les « Atteint » de
latence et de débit affichés le 16/12 provenaient du modèle de démonstration
de 12 lignes (voir l'[archive](results/evidence/archive_demo_2026-12-16/)).
Sur le vrai modèle, ces deux cibles ne sont pas atteintes en requête
unitaire séquentielle sur l'Intel Windows de référence. L'Apple M5 atteint les
cibles sur batterie, mais une campagne Mac sur secteur reste nécessaire pour
une comparaison équitable; les écarts ne peuvent pas être attribués au seul
système d'exploitation. L'analyse est dans le
[rapport](docs/rapport.md#06-benchmarks-obligatoires).

| Gate | Statut | Preuve principale |
|---|---|---|
| G0 · Cadrage et cibles | **PARTIEL** | Cahier des charges et KPI ci-dessus ; cibles non datées avant la première campagne. |
| G1 · Baseline | **PASS** | [Dataset, split et métriques](docs/rapport.md), [artefact et provenance](artifacts/model_metadata.json). |
| G2 · Profiling | **PASS** | [Script](scripts/benchmark.py), [mesures brutes par requête](results/evidence/benchmark_2026-12-17_secteur/), décomposition de l'overhead et analyse du goulot dans le [rapport](docs/rapport.md). |
| G3 · Variante et compromis | **PASS** | [Logistique vs forêt](docs/rapport.md), batch 1/4/16, concurrence 1/4, secteur vs batterie. |
| G4 · Déploiement et tests | **PASS** | API FastAPI servant un artefact vérifié, [exemple](#exemple-de-requête), Dockerfile, [tests nominal/422](tests/test_home.py). |
| G5 · Monitoring | **PASS** | `/metrics`, `/model/info`, seuil de 1 %, [anomalie contrôlée et réaction](results/evidence/monitoring_smoke.json). |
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
redonne exactement la même balanced accuracy (57,229 %). Le manifeste, les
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
  rapport.pdf      version paginée du 16/12 (antérieure à la campagne corrigée)
results/evidence/  mesures brutes, KPI et scénario de monitoring
examples/
  entrées de démonstration autorisées et exemples de requêtes
```

## Limites de la base

Le CSV versionné dans `data/` est un échantillon pédagogique minimal, utilisé
seulement par les tests ; le benchmark refuse de mesurer un modèle entraîné
dessus. La qualité et la comparaison logistique/forêt ont été mesurées sur
Apple M5 (16/12); la campagne API de référence sur un portable Windows et
une campagne complémentaire sur Apple M5 sur batterie ont été réalisées le
17/12. Ce sont des mesures locales, pas une promesse de SLA. Les résultats
sont comparés descriptivement, mais ne permettent pas d'isoler l'effet du
matériel ou de l'OS, car les états d'alimentation diffèrent. L'échantillon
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
