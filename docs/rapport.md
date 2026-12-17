# Brawlédiction — Rapport de projet

**Noah Gogeon & Enzo Nguyen — ESEO**

**Référence du projet choisi : P10 - IA as a Service avec FastAPI**

**Dépôt public GitHub :** https://github.com/Noahgog/architecture-ia-P10-GOGEON-NGUYEN

Nous avons réalisé ce projet ensemble, en partageant le développement de
l'interface et de l'API, le choix et l'évaluation du modèle, les
expérimentations et la rédaction des livrables.

## Sujet et objectifs P10

**Intitulé du sujet : P10 - IA as a Service avec FastAPI**

**Guide :** *Guide projet étudiant - Architectures de l'IA*

**Contexte :** un modèle entraîné doit devenir un service utilisable par une application.

**Objectif :** passer du modèle à une API d'inférence et mesurer la latence bout-en-bout.

L'architecture étudiée suit le flux demandé :
`Client → API FastAPI → preprocessing → modèle → postprocessing → réponse`.
Le traitement des catégories, l'inférence et la formation de la réponse sont
mesurés séparément afin de quantifier le coût ajouté par le service.

| Travail demandé | Ce que nous avons réalisé |
|---|---|
| Choisir un petit modèle existant | Nous avons comparé une régression logistique à une baseline majoritaire et à une forêt aléatoire sur le même holdout; nous retenons la logistique. Voir [baseline](#04-baseline-et-solution-retenue) et [comparaison des variantes](#05-comparaison-des-variantes). |
| Créer `/predict` | Endpoint FastAPI avec validation Pydantic, encodage des catégories, prédiction et réponse JSON. Voir [code API](../app/main.py). |
| Mesurer la latence modèle seule | Mesure hors API et comparaison logistique/forêt; les campagnes mesurent aussi la durée d'inférence dans le serveur. Voir [variantes](#05-comparaison-des-variantes) et [benchmarks](#06-benchmarks-obligatoires). |
| Mesurer la latence API | Cinq répétitions de 200 requêtes sur Apple M5 et Intel Windows, avec les mêmes états secteur comparés séparément. |
| Tester des requêtes successives et concurrentes | C1 et C4 sont mesurées; une seule requête ou quatre clients concurrents décrivent la charge client, pas un nombre de workers à déployer. |
| Comparer batch et requête unitaire | Tailles de batch 1, 4 et 16, avec débit en requêtes/s et instances/s. |
| Livrables | Code API, scripts de charge, tableaux et preuves brutes, schémas dans [l'architecture](architecture.md). |

### Mesures attendues par le guide

Les chiffres API ci-dessous comparent les deux campagnes secteur; le choix du
modèle est comparé aux variantes sur le même jeu et le même holdout. Les
campagnes et leurs `summary.csv` constituent la source des mesures.

| Métrique | Apple M5, secteur | Intel Windows, secteur | Comparaison et preuve |
|---|---:|---:|---|
| Latence modèle p50, C1/B1 | 0,8362 ms | 1,2971 ms | Logistique seule : 0,8425 ms contre 5,1160 ms pour la forêt (×6,1 plus lente); [comparaison](../results/evidence/model_comparison_logistic.json) et [forêt](../results/evidence/model_comparison_random_forest.json). |
| Latence API p95, C1/B1 | 2,0307 ms | 32,7506 ms | Même alimentation secteur; [résumés Mac](../results/evidence/benchmark_2026-12-17_mac_secteur/summary.csv) et [Windows](../results/evidence/benchmark_2026-12-17_secteur/summary.csv). |
| Throughput HTTP, C1/B1 | 556,5097 req/s | 59,2478 req/s | À charge C4/B1 : 775,9405 contre 258,3846 req/s; mêmes [résumés](../results/evidence/benchmark_2026-12-17_mac_secteur/summary.csv) et [Windows](../results/evidence/benchmark_2026-12-17_secteur/summary.csv). |
| Taux d'erreur HTTP valide | 0 % | 0 % | Aucun échec sur les 6 000 requêtes de chaque campagne; détails dans les résumés cités ci-dessus. |
| CPU / GPU | CPU 63,6 % en C1/B1, 91,6 % en C4/B1; GPU non utilisé | CPU 34,8 % en C1/B1, 75,0 % en C4/B1; GPU non utilisé | Inférence CPU, GPU non pertinent pour ce modèle; pourcentages CPU par processus/mesure, non normalisés entre systèmes. |
| Overhead du service (critère P10), C1/B1 | 0,8481 ms (49,43 %) | 6,8926 ms (68,91 %) | Décomposition modèle/framework/transport dans le tableau de [comparaison secteur](#06-benchmarks-obligatoires). |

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

## 03. Environnements

Deux machines ont servi. L'Apple M5 sur secteur est la référence API, car
c'est la machine de développement et de démonstration et ses résultats C1/B1
atteignent les cibles. La campagne Intel Windows sur secteur fournit la
comparaison à alimentation identique; les campagnes sur batterie permettent
d'observer l'effet de l'alimentation par machine. Les écarts Mac/Windows ne
peuvent toutefois être attribués au seul matériel ou système d'exploitation.
L'état d'alimentation pendant l'évaluation de qualité du 16/12 n'est pas
consigné dans ses métadonnées.

| | Qualité et variantes (16/12) | Intel Windows secteur (17/12) | Intel Windows batterie (17/12) | Apple M5 batterie (17/12) | Apple M5 secteur (17/12, référence) |
|---|---|---|---|---|---|
| Machine | Apple M5, 10 CPU logiques, 16 GiB | Intel Core Ultra 7 155H, 22 threads, 15,4 GiB | Intel Core Ultra 7 155H, 22 threads, 15,4 GiB | Apple M5, 10 CPU logiques, 16 GiB | Apple M5, 10 CPU logiques, 16 GiB |
| OS / Python | macOS 27.0.1, Python 3.9.6 | Windows 11 (build 26300), Python 3.11.8 | Windows 11 (build 26300), Python 3.11.8 | macOS 27.3, Python 3.9.6 | macOS 27.3, Python 3.9.6 |
| Alimentation | non consignée | secteur | batterie | batterie (98 % initial) | secteur (97 % initial) |
| Périmètre | évaluation, logistique vs forêt (modèle seul) | modèle seul et API, batch × concurrence | même protocole | même protocole | même protocole |

- FastAPI 0.115.6, Uvicorn 0.34.0, scikit-learn 1.6.1, NumPy 2.0.2,
  Requests 2.32.3, psutil 6.1.1, Datasets 3.2.0; joblib 1.4.2 sur Windows
  et 1.5.3 sur macOS
- CPU uniquement, float64, aucun GPU/CUDA/FPGA
- API : un processus Uvicorn, un worker, endpoint `/predict` synchrone
  (exécuté dans le thread pool d'AnyIO)
- Client : `requests.post`, une nouvelle connexion TCP par requête, sur
  loopback, même machine que le serveur
- Plan d'alimentation Windows « Équilibré ». Sous Windows,
  `psutil.cpu_freq()` renvoie la fréquence de base (1 400 MHz) et non la
  fréquence réelle ; le benchmark relève donc aussi le compteur « % Processor
  Performance », qui valait 112 à 220 % de la base pendant la campagne sur
  secteur
- Les métadonnées de chaque exécution (commit, CPU, RAM, alimentation,
  versions, provenance des modèles) sont dans les JSON des quatre dossiers :
  [Intel secteur](../results/evidence/benchmark_2026-12-17_secteur/),
  [Intel batterie](../results/evidence/benchmark_2026-12-17_batterie/),
  [Mac secteur](../results/evidence/benchmark_2026-12-17_mac_secteur/) et
  [Mac batterie](../results/evidence/benchmark_2026-12-17_mac_batterie/)
- Les campagnes M5 sont documentées séparément dans
  [`benchmark_2026-12-17_mac_secteur/`](../results/evidence/benchmark_2026-12-17_mac_secteur/)
  et [`benchmark_2026-12-17_mac_batterie/`](../results/evidence/benchmark_2026-12-17_mac_batterie/)
- Dockerfile fourni, mais image non construite ni testée, faute de Docker
  sur les PC utilisés ; toutes les mesures sont natives

Le jeu de 20 000 entrées a été régénéré sur la machine Windows : son SHA-256
est identique à celui du [manifeste](../results/evidence/dataset_manifest.json)
et l'artefact réentraîné y retrouve exactement la balanced accuracy du Mac
(57,23 %).

**Choix matériel.** Le calcul utile d'une prédiction tient en environ
8 multiplications-additions, et le modèle pèse 5,4 Kio de poids (17 Kio
d'artefact) dans un processus de 173 à 190 MiB. Le CPU suffit largement :
un GPU ou un FPGA n'accéléreraient qu'une partie négligeable du temps, dominé
par le Python de scikit-learn et l'overhead HTTP. Le service paraît
déployable en Edge (Raspberry Pi 5) ou sur une petite VM Cloud CPU, mais ces
deux cibles sont **estimées, non mesurées**. Le détail, avec la distinction
mesuré/estimé et les sources de prix, est dans la section
[« Budgets et choix matériel »](architecture.md#budgets-et-choix-matériel)
de l'architecture.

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

Mesures du modèle seul, hors API, sur le même split stratifié du jeu de
20 000 entrées (Apple M5, 16/12/2026, [logistique](../results/evidence/model_comparison_logistic.json),
[forêt](../results/evidence/model_comparison_random_forest.json)).

| Variante | Entraînement | Inférence p50/p95 | Débit | Pickle | Pic RSS |
|---|---:|---:|---:|---:|---:|
| Régression logistique | 0,04 s | 0,84 / 0,98 ms | 1 147,72 préd./s | 12 995 octets | 178,38 MiB |
| Forêt aléatoire ×200 | 5,06 s | 5,12 / 5,35 ms | 200,95 préd./s | 211 557 910 octets | 606,06 MiB |

Les deux pipelines utilisent 678 caractéristiques après one-hot encoding. La
régression utilise `C=1`, `class_weight=balanced` et `max_iter=500`. La forêt
utilise 200 arbres, `class_weight=balanced_subsample` et `n_jobs=1`. La forêt
a un p50 d'inférence environ 6,1 fois plus élevé et son artefact sérialisé est
environ 16 300 fois plus volumineux.

**Décision :** conserver la régression logistique, qui gagne aussi 0,47 point
de balanced accuracy sur ce split.

## 06. Benchmarks obligatoires

### Correction de la campagne du 16/12

Les métadonnées de la première campagne API (`data_path`) montrent que le
serveur et le benchmark utilisaient l'échantillon pédagogique de 12 lignes
(78 caractéristiques), et non le modèle évalué sur 19 863 lignes
(678 caractéristiques). Ses mesures ont été
[archivées](../results/evidence/archive_demo_2026-12-16/) et ne sont plus
utilisées. Pour que l'erreur ne puisse pas se reproduire :

- l'API sert désormais un artefact versionné, `artifacts/model.joblib`
  (17 473 octets), entraîné une fois par `scripts/train_model.py` sur la
  partie entraînement du split stratifié ; son empreinte SHA-256 est vérifiée
  avant le chargement ;
- `GET /model/info` publie la provenance du modèle servi ;
- le benchmark refuse de mesurer si le serveur et lui n'ont pas le même
  modèle, ou si le modèle servi a moins de 1 000 lignes d'entraînement.
  Ces deux refus ont été vérifiés contre un serveur lancé volontairement sur
  l'échantillon de 12 lignes.

Charger l'artefact prend 2,6 ms, contre 235 ms pour réentraîner sur
19 863 lignes (médianes de 7 essais), et l'API n'a plus besoin du CSV pour
démarrer.

### Protocole

La campagne est lancée par une seule commande :

```bash
python -m scripts.run_campaign --output-dir results/evidence/benchmark_<date>_<machine>
```

- configurations : batch 1, 4 et 16 × concurrence 1 et 4 ;
- par configuration : 5 échauffements puis 200 requêtes chronométrées ;
- 5 répétitions, **entrelacées** (C1 r1, C4 r1, C1 r2…) pour que les dérives
  de la machine touchent toutes les configurations de la même manière, soit
  6 000 requêtes au total ;
- valeurs rapportées : médiane des 5 répétitions, [min–max] entre
  répétitions ; mesures brutes par requête dans les `*_raw.csv` ;
- deux campagnes sont faites sur secteur : Apple M5 (référence) et Intel
  Windows (comparaison); des campagnes batterie sur chaque machine mesurent
  séparément l'effet associé à l'alimentation.

Pour chaque requête, trois temps sont relevés : `api_ms` côté client,
`server_ms` (en-tête `x-server-time-ms`, temps passé dans l'application ASGI)
et `server_model_ms` (`model_latency_ms`, inférence seule). L'**overhead du
service** vaut `api_ms − server_model_ms`. Il se décompose en overhead
framework (`server_ms − server_model_ms` : lecture du corps, validation
Pydantic, passage au thread pool, sérialisation JSON) et en overhead
transport/client (`api_ms − server_ms` : connexion TCP, parsing HTTP
d'Uvicorn, bibliothèque cliente). Chaque composante est une médiane par
requête : leur somme n'est donc pas exactement la latence API médiane.

### 3. Latence du modèle seul

Le modèle est appelé directement dans le processus du benchmark, sans réseau
ni serveur, en boucle serrée. On le compare au temps d'inférence mesuré dans
le serveur (`model_latency_ms`).

| Batch | Apple M5 : modèle seul | Apple M5 : coût par instance | Apple M5 : modèle dans le serveur C1 / C4 | Intel : modèle seul | Intel : modèle dans le serveur C1 / C4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,84 ms | 0,84 ms | 0,87 ms / 0,91 ms | 1,30 ms | 3,43 ms / 1,52 ms |
| 4 | 0,83 ms | 0,21 ms | 0,86 ms / 0,92 ms | 1,30 ms | 3,43 ms / 1,53 ms |
| 16 | 0,85 ms | 0,05 ms | 0,88 ms / 0,94 ms | 1,34 ms | 3,06 ms / 1,63 ms |

La latence du modèle ne dépend presque pas de la taille du batch : passer de
1 à 16 matchs ne coûte rien de plus, sur les deux machines. Ce temps est donc
un **coût fixe par appel**, et non du calcul. Après le one-hot, une instance
n'active que 8 caractéristiques sur 678 : la régression logistique fait
environ 8 multiplications-additions par match. Les 0,8 à 1,3 ms viennent de
scikit-learn autour de ce calcul : validation des entrées,
`ColumnTransformer`, conversion des listes Python en tableau d'objets,
`OneHotEncoder`. Le batching amortit ce coût fixe (×16 en instances par
appel).

Sur l'Apple M5, l'inférence coûte presque autant dans le serveur qu'en boucle
serrée (0,87 contre 0,84 ms en C1). Sur l'Intel, elle est **2,6 fois plus
lente dans le serveur en séquentiel (C1)**, mais seulement 1,2 fois sous
concurrence (C4). En C1, le serveur reste inactif entre deux requêtes ; sur
ce CPU hybride, la gestion d'énergie peut alors abaisser la fréquence ou
placer le thread sur un cœur basse consommation. Cette explication est une
hypothèse cohérente avec les mesures, pas une observation directe.

### 4. Latence API et overhead du service

Référence, Apple M5 sur secteur :

![Décomposition de la latence /predict sur Apple M5, secteur](benchmark_overhead_mac.svg)

| C | B | API p50 [min–max] | API p95 | API p99 | Modèle (serveur) | Framework | Transport + client | Overhead service | Part de l'overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1,72 ms [1,70–1,75] | 2,03 ms | 2,30 ms | 0,87 ms | 0,22 ms | 0,63 ms | 0,85 ms | 49 % |
| 1 | 4 | 1,73 ms [1,71–1,74] | 1,90 ms | 2,16 ms | 0,86 ms | 0,23 ms | 0,63 ms | 0,86 ms | 50 % |
| 1 | 16 | 1,79 ms [1,77–1,79] | 1,96 ms | 2,13 ms | 0,88 ms | 0,26 ms | 0,64 ms | 0,90 ms | 51 % |
| 4 | 1 | 5,01 ms [4,56–5,63] | 6,96 ms | 7,83 ms | 0,91 ms | 2,31 ms | 1,82 ms | 3,91 ms | 79 % |
| 4 | 4 | 4,76 ms [4,58–5,53] | 6,46 ms | 6,96 ms | 0,92 ms | 2,33 ms | 1,73 ms | 3,74 ms | 79 % |
| 4 | 16 | 5,44 ms [4,90–5,61] | 6,96 ms | 7,50 ms | 0,94 ms | 2,60 ms | 1,66 ms | 4,25 ms | 79 % |

Comparaison, Intel Core Ultra 7 155H sous Windows, sur secteur
([figure](benchmark_overhead.svg)) :

| C | B | API p50 [min–max] | API p95 | API p99 | Modèle (serveur) | Framework | Transport + client | Overhead service | Part de l'overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 10,22 ms [8,27–25,85] | 32,75 ms | 34,33 ms | 3,43 ms | 1,05 ms | 5,34 ms | 6,89 ms | 69 % |
| 1 | 4 | 12,77 ms [9,21–22,31] | 32,59 ms | 34,20 ms | 3,43 ms | 1,05 ms | 9,00 ms | 10,01 ms | 78 % |
| 1 | 16 | 9,55 ms [5,51–26,24] | 33,04 ms | 35,40 ms | 3,06 ms | 1,12 ms | 4,05 ms | 5,30 ms | 58 % |
| 4 | 1 | 10,75 ms [10,10–20,94] | 34,60 ms | 41,00 ms | 1,52 ms | 3,70 ms | 4,56 ms | 9,27 ms | 85 % |
| 4 | 4 | 10,89 ms [9,87–12,52] | 31,19 ms | 36,77 ms | 1,53 ms | 3,28 ms | 4,69 ms | 9,13 ms | 85 % |
| 4 | 16 | 11,84 ms [11,33–14,07] | 35,50 ms | 41,45 ms | 1,63 ms | 3,85 ms | 5,25 ms | 10,10 ms | 85 % |

**Critère P10, l'overhead du service.** En requête unitaire séquentielle
(C1/B1), le service ajoute **0,85 ms** autour d'une inférence de 0,87 ms sur
l'Apple M5 : l'overhead représente 49 % de la latence vue par le client, et
la latence API médiane (1,72 ms) vaut environ deux fois le modèle seul. Sur
l'Intel, il ajoute 6,89 ms autour de 3,43 ms d'inférence (69 %), dont
5,34 ms de transport et de client HTTP. Sous concurrence 4, l'overhead monte
à 79 % (Mac) et 85 % (Intel) : c'est le framework qui grossit, car les
requêtes se disputent le même processus.

### 5. Requêtes successives et concurrentes

Apple M5, secteur :

| C | B | Requêtes/s [min–max] | Instances/s | CPU serveur (1 cœur = 100 %) | Pic RSS serveur | Erreurs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 557 [544–569] | 557 | 64 % | 173 MiB | 0 % |
| 1 | 4 | 560 [551–566] | 2 239 | 64 % | 173 MiB | 0 % |
| 1 | 16 | 542 [541–550] | 8 667 | 64 % | 173 MiB | 0 % |
| 4 | 1 | 776 [727–824] | 776 | 92 % | 173 MiB | 0 % |
| 4 | 4 | 806 [737–834] | 3 223 | 95 % | 173 MiB | 0 % |
| 4 | 16 | 729 [696–792] | 11 662 | 93 % | 173 MiB | 0 % |

Intel Windows, secteur :

| C | B | Requêtes/s [min–max] | Instances/s | CPU serveur (1 cœur = 100 %) | Pic RSS serveur | Erreurs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 59 [45–67] | 59 | 35 % | 183 MiB | 0 % |
| 1 | 4 | 60 [49–71] | 239 | 26 % | 183 MiB | 0 % |
| 1 | 16 | 63 [43–90] | 1 002 | 20 % | 183 MiB | 0 % |
| 4 | 1 | 258 [199–270] | 258 | 75 % | 184 MiB | 0 % |
| 4 | 4 | 276 [229–288] | 1 105 | 71 % | 184 MiB | 0 % |
| 4 | 16 | 236 [222–270] | 3 780 | 83 % | 185 MiB | 0 % |

Les deux machines réagissent très différemment à la concurrence. Sur
l'Intel, passer de 1 à 4 requêtes simultanées multiplie le débit par
4,4 (59 → 258 req/s en B1) sans dégrader la latence médiane
(10,2 → 10,7 ms) : en C1, le serveur passe l'essentiel de son temps à
attendre. Sur l'Apple M5, le serveur est déjà occupé à 64 % d'un cœur en
C1 ; la concurrence 4 n'ajoute que 39 % de débit (557 → 776 req/s), triple
la latence médiane (1,72 → 5,01 ms) et sature le processus (92 à 95 %
d'un cœur). Un seul processus Python exécute à la fois la boucle
d'événements d'Uvicorn et le thread pool de l'endpoint synchrone, et le GIL
sérialise ce travail : **le worker unique est le goulot sous charge**, alors
que les machines comptent 10 et 16 cœurs. C'est ce que la variante
multi-workers doit attaquer.

**Variabilité et queue de transport.** Dans les mesures brutes, la part de
requêtes où `api_ms − server_ms > 15 ms` vaut :

| Campagne | C1 (tous batchs) | C4 (tous batchs) | C1/B1 |
|---|---:|---:|---:|
| Apple M5, secteur | 0/3 000 (0 %) | 1/3 000 (0,03 %) | 0/1 000 (0 %) |
| Apple M5, batterie | 0/3 000 (0 %) | 0/3 000 (0 %) | 0/1 000 (0 %) |
| Intel Windows, secteur | 1 276/3 000 (42,5 %) | 864/3 000 (28,8 %) | 455/1 000 (45,5 %) |
| Intel Windows, batterie | 1 040/3 000 (34,7 %) | 911/3 000 (30,4 %) | 388/1 000 (38,8 %) |

Sur Windows, ces requêtes lentes forment un second mode autour de +25 ms,
qui fixe le p95 vers 33 ms. Ce surcoût se situe entre le client et
l'application ASGI (`server_ms` reste stable). Plusieurs causes ont été
écartées : l'échantillonnage mémoire, le contenu de la requête, l'algorithme
de Nagle (`TCP_NODELAY` actif) et l'alimentation sur batterie. Il
n'apparaît pratiquement pas sur Mac, mais machines, systèmes et versions de
Python diffèrent : la comparaison ne permet pas d'en isoler la cause.

### 6. Batch contre requête unitaire

| Machine | Concurrence | B1 (instances/s) | B16 (instances/s) | Gain | Latence p50 B1 → B16 |
|---|---:|---:|---:|---:|---:|
| Apple M5, secteur | 1 | 557 | 8 667 | ×15,6 | 1,72 → 1,79 ms |
| Apple M5, secteur | 4 | 776 | 11 662 | ×15,0 | 5,01 → 5,44 ms |
| Intel Windows, secteur | 1 | 59 | 1 002 | ×16,9 | 10,22 → 9,55 ms |
| Intel Windows, secteur | 4 | 258 | 3 780 | ×14,6 | 10,75 → 11,84 ms |

Le batch est le levier le plus efficace sur les deux machines : il multiplie
par 15 à 17 le nombre de matchs prédits par seconde sans dégrader la
latence par requête, car le coût fixe par appel (modèle et HTTP) est
partagé entre 16 instances.

### Effet de l'alimentation, séparé par machine

| Mesure (B1) | Apple M5 secteur | Apple M5 batterie | Intel secteur | Intel batterie |
|---|---:|---:|---:|---:|
| Modèle seul p50 | 0,84 ms | 0,83 ms | 1,30 ms | 2,35 ms |
| Débit C1 | 557 req/s | 553 req/s | 59 req/s | 56 req/s |
| Débit C4 | 776 req/s | 752 req/s | 258 req/s | 179 req/s |
| API p95, C1 | 2,03 ms | 2,14 ms | 32,75 ms | 32,60 ms |

Le Mac ne varie presque pas entre secteur et batterie. Sur l'Intel, la
batterie rend le modèle 1,8 fois plus lent et réduit le débit C4 de 31 %,
tandis que le p95 C1 ne bouge pas, ce qui confirme que la queue de latence
n'est pas liée au calcul. Pour dimensionner, il faut mesurer dans l'état
d'alimentation de la cible. Preuves :
[Mac secteur](../results/evidence/benchmark_2026-12-17_mac_secteur/),
[Mac batterie](../results/evidence/benchmark_2026-12-17_mac_batterie/),
[Intel secteur](../results/evidence/benchmark_2026-12-17_secteur/) et
[Intel batterie](../results/evidence/benchmark_2026-12-17_batterie/) ;
figures sur batterie : [Mac](benchmark_overhead_mac_batterie.svg) et
[Intel](benchmark_overhead_batterie.svg).

### Variante multi-workers (Intel Windows, secteur)

Sous charge, le goulot identifié est le processus Python unique. La variante
lance Uvicorn avec 1, 2 puis 4 workers (`run_campaign --workers N`) ; CPU et
RSS sont alors additionnés sur **tout l'arbre de processus** du serveur
(lanceur, superviseur et workers). Les trois configurations ont été mesurées
dans la même séance, sur secteur, avec le même artefact, aux concurrences 1, 4
et 8 et aux batchs 1 et 16 (5 répétitions × 200 requêtes). Les données sont
dans [`benchmark_2026-12-17_workers/`](../results/evidence/benchmark_2026-12-17_workers/)
et la synthèse dans
[`workers_comparison.csv`](../results/evidence/benchmark_2026-12-17_workers/workers_comparison.csv).

![Effet du nombre de workers Uvicorn](benchmark_workers.svg)

Batch 1 :

| C | Workers | Requêtes/s [min–max] | Gain vs 1 worker | API p50 | API p95 | Overhead framework | CPU serveur (somme, 1 cœur = 100 %) | RSS serveur (somme) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 74 [66–125] | ×1,00 | 8,63 ms | 32,43 ms | 0,95 ms | 31 % | 190 MiB |
| 1 | 2 | 78 [58–106] | ×1,06 | 8,07 ms | 32,64 ms | 1,09 ms | 33 % | 383 MiB |
| 1 | 4 | 67 [65–85] | ×0,91 | 8,83 ms | 32,95 ms | 1,12 ms | 40 % | 731 MiB |
| 4 | 1 | 180 [96–234] | ×1,00 | 17,34 ms | 45,58 ms | 5,60 ms | 51 % | 190 MiB |
| 4 | 2 | 190 [124–229] | ×1,06 | 17,64 ms | 50,94 ms | 3,02 ms | 53 % | 383 MiB |
| 4 | 4 | 194 [162–248] | ×1,08 | 14,67 ms | 48,27 ms | 1,72 ms | 83 % | 730 MiB |
| 8 | 1 | 173 [91–261] | ×1,00 | 40,08 ms | 87,53 ms | 18,17 ms | 51 % | 194 MiB |
| 8 | 2 | 246 [172–280] | ×1,43 | 27,52 ms | 67,40 ms | 8,20 ms | 79 % | 384 MiB |
| 8 | 4 | 226 [180–264] | ×1,31 | 28,33 ms | 94,13 ms | 5,61 ms | 82 % | 731 MiB |

**Lecture.**

- **L'overhead framework diminue bien avec les workers** : à concurrence 8,
  il passe de 18,2 ms (1 worker) à 8,2 ms (2) puis 5,6 ms (4). Les requêtes
  ne se disputent plus le GIL d'un seul processus.
- **Le débit, lui, progresse peu** : aucun gain en séquentiel (C1), +6 à +8 %
  à C4, et +43 % au mieux à C8 avec 2 workers (173 → 246 req/s). 4 workers
  ne font pas mieux que 2.
- **Le CPU n'est pas saturé** : même avec 4 workers, l'arbre serveur
  consomme au plus 83 % d'un cœur au total, et le client de charge au plus
  49 %. Sur ce PC, le débit est limité par l'attente de chaque requête,
  dominée par la queue de transport Windows (21 à 31 % des requêtes à plus
  de 15 ms, selon la configuration), et non par le calcul.
- **La mémoire croît linéairement** : 190, 383 puis 731 MiB. Dès 2 workers,
  le pic RSS dépasse la cible de 256 MiB : chaque worker recharge Python,
  NumPy, scikit-learn et FastAPI.

**Décision.** Sur cette machine, plusieurs workers coûtent ×2 à ×4 en mémoire
pour un gain de débit faible et irrégulier : nous gardons **1 worker**. Sur
l'Apple M5, la situation est différente, car un seul worker y sature déjà
92 à 95 % de son cœur à concurrence 4 : c'est là que la variante a le plus de
chances d'être rentable, au prix du budget mémoire. Elle n'y a pas encore été
mesurée (`python -m scripts.run_campaign --workers 2 …`).

**Variabilité entre séances.** Dans cette série, 1 worker sert 180 req/s à
C4/B1, contre 258 req/s lors de la campagne de référence du matin, avec le
même code serveur. Les plages [min–max] entre répétitions sont larges sur ce
portable : seules les comparaisons faites dans une même séance sont fiables.

## 07. KPI et gates

| KPI | Cible | Apple M5, secteur (référence) | Intel Windows, secteur (comparaison) |
|---|---:|---|---|
| Latence API p95, C1/B1 | ≤ 20 ms | 2,03 ms — **Atteint** | 32,75 ms — **Non atteint** |
| Débit HTTP, C1/B1 | ≥ 200 req/s | 557 req/s — **Atteint** | 59 req/s — **Non atteint** |
| Balanced accuracy du modèle déployé | ≥ 55 % | 57,23 % — **Atteint** | 57,23 % — **Atteint** |
| Pic RSS serveur, C1/B1 | ≤ 256 MiB | 172,86 MiB — **Atteint** | 182,91 MiB — **Atteint** |
| Erreurs HTTP valides | ≤ 1 % | 0 % — **Atteint** | 0 % — **Atteint** |
| Overhead de service, C1/B1 (indicateur P10) | — | 0,85 ms (49,43 %) | 6,89 ms (68,91 %) |
| Débit HTTP, C4/B1 (indicateur) | — | 776 req/s | 258 req/s |
| Requêtes lentes `api_ms − server_ms > 15 ms`, C1/B1 (indicateur) | — | 0/1 000 (0 %) | 455/1 000 (45,50 %) |
| Taille de l'artefact (indicateur) | — | 17 473 octets | 17 473 octets |

*Cibles formalisées après la première campagne exploratoire ; elles ne sont
pas présentées comme préenregistrées et n'ont pas été modifiées après les
campagnes corrigées.

Les cibles « atteintes » annoncées le 16/12 provenaient du modèle de
démonstration; elles ont été retirées. Sur le modèle réel, l'Apple M5 secteur
satisfait les cibles C1/B1 et l'Intel Windows secteur ne les atteint pas.
Sur l'Intel, C4/B1 dépasse 200 req/s mais son p95 reste à 34,60 ms; le
batching augmente surtout les instances traitées par seconde. La comparaison
à alimentation identique améliore l'équité, sans isoler causalement le
matériel ou le système d'exploitation.

- G0 Cadrage : **PARTIEL**, les cibles ont été formalisées après une campagne.
- G1 Baseline : **PASS**, artefact versionné avec provenance.
- G2 Profiling : **PASS**, mesures brutes par requête, décomposition de
  l'overhead, goulot identifié.
- G3 Variante : **PASS**, logistique vs forêt, batch, concurrence,
  alimentation et multi-workers (avant/après mesuré).
- G4 Déploiement/tests : **PASS**
- G5 Monitoring : **PASS**, taux d'erreur, journal par requête et dérive
  simulée détectée par le taux de catégories inconnues.
- G6 Décision finale : **PASS**, les cibles non atteintes sont analysées et
  la décision en tient compte.

## 08. Monitoring et reproductibilité

- `/health` : processus vivant
- `/health/ready` : modèle chargé et source du modèle
- `/model/info` : provenance du modèle servi (données, empreintes, taille, PID)
- `/metrics` : compteurs, erreurs HTTP 422, latences modèle p50/p95/p99 et
  indicateur de dérive (`categorical_values_total`,
  `unknown_categories_total`, `instances_with_unknown_total`,
  `unknown_category_rate`)
- en-tête `x-server-time-ms` sur chaque réponse
- journal CSV par requête, activé par `BRAWL_REQUEST_LOG=<fichier>` :
  horodatage, PID du worker, statut HTTP, taille du batch, latence du modèle,
  temps serveur et nombre de catégories inconnues
  ([exemple](../results/evidence/request_log_drift_smoke.csv))

**Alerte sur les erreurs.** Scénario contrôlé : cinq requêtes invalides,
taux d'erreur 100 % pour un seuil de 1 %, alerte déclenchée
([preuve](../results/evidence/monitoring_smoke.json)).

**Alerte sur la dérive (simulée).** Le `OneHotEncoder` ignore en silence une
carte ou un brawler absent de l'entraînement : l'API répond HTTP 200, sans
erreur ni hausse de latence, avec une prédiction privée de cette
information. `scripts/drift_smoke.py` envoie à l'API 500 matchs du jeu de
test (trafic nominal), puis les mêmes matchs dont 20 % reçoivent un brawler
inventé « de la saison suivante » et 10 % une carte nouvelle
([preuve](../results/evidence/drift_smoke.json)) :

| Phase | Réponses HTTP 200 | Valeurs inconnues | Matchs touchés | Taux de catégories inconnues | Alerte (seuil 2 %) |
|---|---:|---:|---:|---:|---|
| Nominale | 50/50 | 0/4 000 | 0 % | 0 % | non |
| Dérive simulée | 50/50 | 134/4 000 | 25,2 % | 3,35 % | **oui** |

Sur ces 500 matchs labellisés, la balanced accuracy de l'artefact passe de
53,7 % à 52,7 %. Cet écart d'un point est du même ordre que l'incertitude
d'un échantillon de 500 matchs : il illustre le sens de l'effet sans le
quantifier. Le point important est ailleurs : sans l'indicateur, cette dérive
serait invisible. **Action recommandée :** repérer les catégories inconnues
dans le journal, collecter des matchs récents labellisés, réentraîner
l'artefact avec `scripts.train_model`, vérifier sa balanced accuracy avant
déploiement.

**Limite multi-workers.** Les compteurs de `/metrics` sont propres à chaque
worker : avec `--workers N`, chaque appel interroge un worker au hasard. Le
journal CSV, lui, porte le PID de chaque worker et peut être agrégé. En
production, il faudrait un collecteur commun (par exemple Prometheus en mode
multi-processus).

Préparer exactement le jeu évalué, puis l'artefact :

```bash
python -m scripts.prepare_brawl_data --limit 20000 \
  --shuffle-buffer-size 10000 --seed 42 \
  --revision 413456f142b8e9a14d96da65ab9e51a0e25ea922 \
  --output results/brawlstars_ranked_season56_20k.csv \
  --metadata-output results/evidence/dataset_manifest.json
python -m scripts.train_model --data results/brawlstars_ranked_season56_20k.csv
```

Puis lancer les vérifications, l'application et la campagne :

```bash
python -m unittest discover -s tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8001
python -m scripts.run_campaign --output-dir results/evidence/benchmark_<date> \
  --figure docs/benchmark_overhead.svg
```

## 09. Livrables

| Livrable | Preuve dans le dépôt |
|---|---|
| Code API | [`app/main.py`](../app/main.py) : FastAPI, validation, endpoints, métriques, chronométrage serveur |
| Notebook/script de charge | [`scripts/benchmark.py`](../scripts/benchmark.py) et [`scripts/run_campaign.py`](../scripts/run_campaign.py) : modèle seul, API, décomposition de l'overhead, concurrence, batch, CPU/RSS |
| Tableau de mesures | [`summary.csv` Apple M5](../results/evidence/benchmark_2026-12-17_mac_secteur/summary.csv) (référence), [`summary.csv` Intel](../results/evidence/benchmark_2026-12-17_secteur/summary.csv) (comparaison) et mesures brutes par requête dans chaque dossier `results/evidence/benchmark_2026-12-17_*` |
| Schéma d'architecture | [`docs/architecture.md`](architecture.md) : flux logique, artefact, frontières de mesure, matériel, budgets Edge/Cloud/GPU/FPGA |
| Variante et monitoring | [`scripts/compare_workers.py`](../scripts/compare_workers.py), [`scripts/drift_smoke.py`](../scripts/drift_smoke.py) et leurs preuves dans `results/evidence/` |

## 10. Conclusion

### Quel est le principal goulot d'étranglement observé ?

Nous observons que le calcul du modèle est négligeable : environ
8 multiplications-additions et
0,84 ms de modèle seul p50 sur le Mac, contre 1,30 ms sur Windows secteur.
Le coût autour de l'inférence domine. En C1/B1, l'overhead du service vaut
0,85 ms (49,43 % de la latence) sur Mac secteur et 6,89 ms (68,91 %) sur
Windows secteur; le transport/client seul représente 0,63 ms contre
5,34 ms. La queue de transport Windows est visible dans les deux états
d'alimentation, alors qu'elle n'apparaît pas dans les mesures Mac, mais sa
cause exacte n'est pas isolée. Sous C4, le CPU du service monte à 91,6–95,0 %
d'un cœur sur Mac et 71–83 % sur Windows : un seul worker Python devient le
goulot sous concurrence.

### Quel compromis accuracy / latence / mémoire / throughput avons-nous retenu ?

Nous gardons la régression logistique : 57,23 % de balanced accuracy,
un artefact de 17 473 octets, au plus 172,92 MiB de RSS sur le Mac secteur
et 0 % d'erreur HTTP valide. La référence Mac secteur atteint les cibles
C1/B1 (p95 2,03 ms, 557 req/s); la comparaison Intel Windows secteur
ne les atteint pas (32,75 ms, 59 req/s). Sur Windows, C4/B1 franchit
le débit (258 req/s), mais pas le p95 (34,60 ms). Le serveur cible
reste un worker Uvicorn servant l'artefact vérifié. C1/C4 et B1/B4/B16 sont
des conditions de charge côté clients, non une configuration à déployer.

### Pourquoi l'architecture que nous avons retenue est-elle préférable à l'alternative testée ?

Nous préférons la régression logistique à la forêt aléatoire, moins précise
sur ce split : 56,76 % de balanced
accuracy contre 57,23 %. Mesurée hors API sur la même machine (Apple M5),
son p50 d'inférence est environ 6,1 fois plus élevé, son pickle environ
16 300 fois plus volumineux (212 Mo contre 13 Ko), et son pic RSS passe de
178 à 606 MiB. Comme le coût par appel pèse déjà sur la latence et que le
serveur approche la saturation d'un cœur sous charge, la forêt alourdirait
précisément les goulots identifiés. Servir un artefact plutôt que
réentraîner au démarrage rend aussi le service reproductible (empreinte
vérifiée), indépendant du CSV, et environ 90 fois plus rapide à démarrer.

Face à la variante multi-workers, le worker unique reste préférable sur le
PC Intel : 2 ou 4 workers réduisent l'overhead framework sous charge, mais
n'augmentent le débit que de 0 à 43 % tout en multipliant la mémoire par 2
à 4 (au-delà de la cible de 256 MiB). Le goulot de cette machine est
l'attente côté transport, que des workers supplémentaires ne suppriment pas.

### Quelles métriques devrions-nous monitorer après déploiement ?

- **Latence :** nous suivrions les latences API p50/p95/p99 et leur décomposition (modèle,
  framework via `x-server-time-ms`, transport), car c'est l'overhead qui
  domine.
- **Charge :** nous suivrions le débit en requêtes/s et en instances/s, la taille moyenne des
  batchs, CPU et RSS du processus, concurrence active.
- **Erreurs :** nous suivrions les erreurs HTTP 422 et 5xx.
- **Machine :** nous suivrions l'état d'alimentation et la fréquence effective du CPU. Sur le
  portable Intel, la batterie rend le modèle 1,8 fois plus lent ; sur
  l'Apple M5, l'effet mesuré est négligeable.
- **Modèle :** nous suivrions la provenance du modèle servi (`/model/info`),
  le taux de catégories inconnues (`unknown_category_rate`, déjà exposé et
  testé par le scénario de dérive), le taux de prédiction par classe et,
  dès que des résultats réels arrivent, la balanced accuracy.

### Quelle serait notre prochaine amélioration si nous avions plus de temps ?

1. Nous isolerions la queue de transport mesurée sur Windows en contrôlant le plan
   d'alimentation, le client HTTP keep-alive et les versions logicielles;
   la comparaison actuelle ne permet pas d'en identifier la cause.
2. Nous mesurerions la variante multi-workers sur l'Apple M5, où un worker
   sature son cœur sous concurrence, puis comparerions débit, latence, CPU
   agrégé et RSS de l'arbre de processus.
3. Nous réduirions le coût fixe par appel en encodant le one-hot directement en
   indices (8 colonnes actives) avant `LogisticRegression`.

**Décision finale :** nous conservons la régression logistique, servie comme
artefact versionné par une API FastAPI CPU avec un worker Uvicorn. L'Apple M5
sur secteur est la référence d'exécution et satisfait les cibles C1/B1; Intel
Windows secteur reste une comparaison équitable d'alimentation, mais ne
satisfait pas le p95 ni le débit en C1/B1. La concurrence et la taille des
batchs sont des conditions de mesure et des leviers côté client, pas une
configuration à déployer.

**Limites :** échantillon de 20 000 éléments obtenu par mélange borné, et
non tirage global; un seul holdout sur une saison; queue de latence mesurée
sur Windows mais cause non isolée; les plateformes diffèrent par le matériel,
le système d'exploitation et certaines versions logicielles; mesures hors
conteneur; variante multi-workers mesurée sur l'Intel seulement; dérive
étudiée sur un scénario simulé (catégories inconnues), pas sur une vraie
saison suivante. L'image Docker fournie n'a pas été construite ni testée.
