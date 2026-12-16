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
    C[Client / benchmark] --> A[FastAPI /predict]
    A --> P[Validation + encodage OneHot]
    D[(CSV Ranked local)] -.-> M[Pipeline LogisticRegression entraîné]
    P --> M
    M --> Q[Postprocessing]
    Q --> R[JSON response]
```

Le [schéma logiciel et matériel](docs/architecture.md) précise les frontières
de mesure, le CPU/RAM utilisés et les choix Edge/Cloud/FPGA.
## Démarrage rapide

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001
```

Puis ouvrir `http://127.0.0.1:8001/` pour utiliser le formulaire interactif,
ou `http://127.0.0.1:8001/docs` pour tester directement les endpoints.

Les endpoints de santé sont séparés : `/health` vérifie que le processus est
vivant, tandis que `/health/ready` vérifie que les données d'entraînement sont
présentes et que le modèle peut être chargé.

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

Le pickle sert uniquement à comparer la taille des pipelines; l'application
réentraîne son modèle au démarrage et ne charge pas cet artefact.

## Exemple de requête

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8001/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"instances":[{"mode":"brawlBall","map":"Sneaky Fields","team_1_brawlers":["shelly","colt","nita"],"team_2_brawlers":["el primo","poco","rosa"]}]}'
```

Exemple de réponse observée sur l'échantillon Ranked mesuré (la latence varie
selon la machine) :

```json
{"predictions":[{"label":1,"confidence":0.5943}],"model_latency_ms":3.03}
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

Avec l'API démarrée dans un terminal :

```powershell
python -m scripts.benchmark --url http://127.0.0.1:8001/predict --requests 200 --batch-sizes 1,4,16 --server-pid 1234
```

Vérifier d'abord que `/health/ready` répond, puis remplacer `1234` par le PID
du processus Uvicorn local pour mesurer aussi les ressources du serveur. Sans
`--server-pid`, les champs CPU/RSS du serveur restent vides. Pour mesurer la
montée en charge, ajouter `--concurrency 4`; la valeur par défaut (`1`)
conserve le benchmark séquentiel. Le script effectue cinq échauffements puis
200 mesures par batch, et échantillonne le RSS de pointe toutes les 5 ms.
Définir `BRAWL_DATA_PATH` vers le CSV préparé dans les deux terminaux (serveur
et benchmark) pour que le modèle seul et l'API utilisent les mêmes données.

Le script mesure :

- latence modèle seul et latence HTTP bout-en-bout (p50, p95 et p99) ;
- overhead du service ;
- débit en requêtes HTTP/s et en instances (matchs) prédites/s ;
- taux d'erreur ;
- compteurs `/metrics` incluant aussi les erreurs de validation HTTP 422 sur
  `/predict` ;
- CPU et mémoire résidente (RSS) du générateur de charge ;
- CPU moyen, RSS final et RSS de pointe échantillonné du processus serveur
  lorsqu'un PID est fourni. Le CPU de processus est normalisé à un cœur
  logique; le RSS de pointe est une mesure par échantillonnage, pas une trace
  matérielle continue.

La latence API est par requête HTTP, même lorsqu'elle contient plusieurs
instances; le débit d'instances/s multiplie le débit de requêtes par la
taille du batch pour éviter de confondre ces deux mesures.

Les sorties brutes remises sont archivées dans [`results/evidence/`](results/evidence/).
Le protocole exécuté, le tableau comparatif et la conclusion sont dans
[`docs/rapport.md`](docs/rapport.md). La version PDF remise est disponible
dans [`docs/rapport.pdf`](docs/rapport.pdf). Les fichiers JSON associés conservent
la configuration, la version de Python, les dépendances et le matériel.

## KPI et gates ESEO

| KPI | Cible de pilotage* | Résultat observé | Statut | Preuve |
|---|---:|---:|---|---|
| Balanced accuracy sur split stratifié 80/20 | ≥ 55 % | Logistic 57,23 %; forêt 56,76 % | Atteint par le modèle déployé | [Évaluation](results/evidence/evaluation_season56_20k.json), [logistic](results/evidence/model_comparison_logistic.json), [forêt](results/evidence/model_comparison_random_forest.json) |
| Latence API p95, batch 1, concurrence 1 | ≤ 20 ms | 1,88–3,57 ms | Atteint | [Répétition 1](results/evidence/api_concurrency1_repeat1.csv), [répétition 2](results/evidence/api_concurrency1_repeat2.csv), [rapport](docs/rapport.md) |
| Débit HTTP, batch 1, concurrence 1 | ≥ 200 req/s | 304,67–572,02 req/s; même débit en instances/s | Atteint | [Répétition 1](results/evidence/api_concurrency1_repeat1.csv), [répétition 2](results/evidence/api_concurrency1_repeat2.csv) |
| Pic RSS du processus API, batch 1, concurrence 1 | ≤ 256 MiB | 161,98–183,64 MiB | Atteint | [Répétition 1](results/evidence/api_concurrency1_repeat1.csv), [répétition 2](results/evidence/api_concurrency1_repeat2.csv) |
| Erreurs HTTP sur requêtes valides | ≤ 1 % | 0 % sur 200 requêtes par répétition | Atteint | CSV de benchmark et [scénario de monitoring](results/evidence/monitoring_smoke.json) |

*Cibles formalisées le 16/12/2026 après la première campagne; elles ne sont
pas présentées comme préenregistrées. Cette limite laisse G0 partiel.

| Gate | Statut | Preuve principale |
|---|---|---|
| G0 · Cadrage et cibles | **PARTIEL** | Cahier des charges et KPI ci-dessus; cibles non datées avant la première campagne. |
| G1 · Baseline | **PASS** | [Dataset, split et métriques](docs/rapport.md). |
| G2 · Profiling | **PASS** | [Protocole, latence, débit, CPU et RSS](docs/rapport.md). |
| G3 · Variante et compromis | **PASS** | [Mesures logistique vs forêt](docs/rapport.md). |
| G4 · Déploiement et tests | **PASS** | API FastAPI, [exemple](#exemple-de-requête), Dockerfile, [tests nominal/422](tests/test_home.py). |
| G5 · Monitoring | **PASS** | `/metrics`, seuil de 1 %, [anomalie contrôlée et réaction](results/evidence/monitoring_smoke.json). |
| G6 · Décision finale | **PASS** | [Conclusion d'ingénierie](docs/rapport.md), tableau KPI final et comparaison des ressources. |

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
mélange. Le manifeste et les CSV/JSON de mesures ainsi que le script de
préparation sont conservés dans le dépôt; la campagne est donc reproductible
sans archiver le dataset téléchargé.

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
configs/
  model_config.json paramètres baseline, variante et random_state
scripts/
  benchmark.py     charge et comparaison modèle/API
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
  rapport.pdf      rapport final paginé prêt pour remise
results/evidence/  mesures brutes, KPI et scénario de monitoring
examples/
  entrées de démonstration autorisées et exemples de requêtes
```

## Limites de la base

Le CSV versionné est un échantillon pédagogique minimal. Il doit être
remplacé par un échantillon réel préparé avec `prepare_brawl_data.py` avant
toute analyse de performance ou de qualité. Les chiffres du rapport sont des
mesures locales sur Apple Silicon, pas une promesse de SLA. L'échantillon
provient des 20 000 premières entrées du flux et l'évaluation est un seul
holdout; la généralisation à d'autres saisons reste à tester.

Le guide complet est disponible dans
[`documents/ArchIA_Guide_Projet_Final_ESEO.pdf`](documents/ArchIA_Guide_Projet_Final_ESEO.pdf).
Il complète le [guide commun](documents/00_Guide_Commun_16_Projets.pdf) et le
[sujet P10](<documents/P10_IA as a Service avec FastAPI.pdf>).
Sources de données : [EliF77/brawlstars-ranked](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
carte déclarant la licence MIT à la révision utilisée. Les noms, marques,
badges et portraits Brawl Stars restent la propriété de leurs ayants droit;
les images externes sont créditées dans l'interface. **Aide IA :**
Copilot a contribué à l'analyse des consignes, au code de mesure et à la
rédaction; les scripts ont été exécutés localement et les limites des
expériences sont explicitées.
