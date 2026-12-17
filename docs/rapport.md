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
(57,229 %).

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
python -m scripts.run_campaign --output-dir results/evidence/benchmark_2026-12-17_secteur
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
ni serveur, en boucle serrée.

| Batch | p50 modèle seul | Coût par instance | p50 modèle dans le serveur, C1 | p50 modèle dans le serveur, C4 |
|---:|---:|---:|---:|---:|
| 1 | 1,30 ms | 1,30 ms | 3,43 ms | 1,52 ms |
| 4 | 1,30 ms | 0,33 ms | 3,43 ms | 1,53 ms |
| 16 | 1,34 ms | 0,08 ms | 3,06 ms | 1,63 ms |

La latence du modèle ne dépend presque pas de la taille du batch : passer de
1 à 16 matchs ne coûte rien de plus. Ce temps est donc un **coût fixe par
appel**, et non du calcul. Après le one-hot, une instance n'active que
8 caractéristiques sur 678 : la régression logistique fait environ
8 multiplications-additions par match. Les 1,3 ms viennent de scikit-learn
autour de ce calcul : validation des entrées, `ColumnTransformer`,
conversion des listes Python en tableau d'objets, `OneHotEncoder`. Le
batching amortit ce coût fixe (×16 en instances par appel).

Le même calcul est **2,6 fois plus lent dans le serveur en séquentiel (C1)**
qu'en boucle serrée, mais seulement 1,2 fois plus lent sous concurrence
(C4). En C1, le serveur reste inactif entre deux requêtes. Sur ce CPU
hybride, la gestion d'énergie peut alors abaisser la fréquence ou placer le
thread sur un cœur basse consommation : un processeur occupé en continu
reste rapide. Cette explication est une hypothèse cohérente avec les
mesures, pas une observation directe.

### 4. Latence API et overhead du service

![Décomposition de la latence /predict](benchmark_overhead.svg)

| C | B | API p50 | API p95 | API p99 | Modèle (serveur) | Framework | Transport + client | Overhead service | Part de l'overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 10,22 ms [8,27–25,85] | 32,75 ms | 34,33 ms | 3,43 ms | 1,05 ms | 5,34 ms | 6,89 ms | 69 % |
| 1 | 4 | 12,77 ms [9,21–22,31] | 32,59 ms | 34,20 ms | 3,43 ms | 1,05 ms | 9,00 ms | 10,01 ms | 78 % |
| 1 | 16 | 9,55 ms [5,51–26,24] | 33,04 ms | 35,40 ms | 3,06 ms | 1,12 ms | 4,05 ms | 5,30 ms | 58 % |
| 4 | 1 | 10,75 ms [10,10–20,94] | 34,60 ms | 41,00 ms | 1,52 ms | 3,70 ms | 4,56 ms | 9,27 ms | 85 % |
| 4 | 4 | 10,89 ms [9,87–12,52] | 31,19 ms | 36,77 ms | 1,53 ms | 3,28 ms | 4,69 ms | 9,13 ms | 85 % |
| 4 | 16 | 11,84 ms [11,33–14,07] | 35,50 ms | 41,45 ms | 1,63 ms | 3,85 ms | 5,25 ms | 10,10 ms | 85 % |

**Critère P10, l'overhead du service :** en requête unitaire séquentielle
(C1/B1), le service ajoute 6,9 ms autour d'une inférence de 3,4 ms : l'overhead
représente 69 % de la latence vue par le client. Par rapport au modèle seul
en boucle serrée (1,3 ms), la latence API médiane est environ 8 fois plus
élevée. Sous concurrence 4, l'overhead représente 85 % de la latence.

### 5. Requêtes successives et concurrentes

| C | B | Requêtes/s | Instances/s | CPU serveur (1 cœur = 100 %) | Pic RSS serveur | Erreurs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 59 [45–67] | 59 | 35 % | ≤ 183 MiB | 0 % |
| 1 | 4 | 60 [49–71] | 239 | 27 % | ≤ 183 MiB | 0 % |
| 1 | 16 | 63 [43–90] | 1 002 | 20 % | ≤ 183 MiB | 0 % |
| 4 | 1 | 258 [199–270] | 258 | 75 % | ≤ 184 MiB | 0 % |
| 4 | 4 | 276 [229–288] | 1 105 | 71 % | ≤ 184 MiB | 0 % |
| 4 | 16 | 236 [222–270] | 3 780 | 83 % | ≤ 185 MiB | 0 % |

Avec 4 requêtes simultanées, le débit est multiplié par 4,4 (59 → 258 req/s
en B1) **sans dégrader la latence médiane** (10,2 → 10,7 ms) : en C1, le
serveur passe l'essentiel de son temps à attendre. En revanche, l'overhead
framework passe de 1,0 à 3,7 ms et le processus serveur atteint 71 à 83 %
d'un cœur. Un seul processus Python exécute à la fois la boucle
d'événements d'Uvicorn et le thread pool de l'endpoint synchrone, et le GIL
sérialise ce travail : à plus forte charge, le serveur sera limité par un
seul cœur alors que la machine en compte 16.

**Variabilité et queue de transport.** Dans les mesures brutes Windows, la
part de requêtes où `api_ms − server_ms > 15 ms` est 1 276/3 000 (42,53 %)
en C1 et 864/3 000 (28,80 %) en C4 sur secteur; sur batterie, elle est
1 040/3 000 (34,67 %) en C1 et 911/3 000 (30,37 %) en C4. En C1/B1, les
parts sont respectivement 45,50 % et 38,80 %. Les campagnes Mac ont 0/3 000
en C1; en C4, 0/3 000 sur batterie et 1/3 000 (0,03 %) sur secteur.
L'overhead lent se situe entre le client et l'application ASGI, mais les
mesures ne permettent pas d'en isoler la cause. Il persiste sur Windows
dans les deux états d'alimentation observés et n'apparaît pratiquement pas
sur Mac; les systèmes, machines et détails d'exécution diffèrent.

### 6. Batch contre requête unitaire

| Concurrence | B1 (instances/s) | B16 (instances/s) | Gain | Latence p50 B1 → B16 |
|---:|---:|---:|---:|---:|
| 1 | 59 | 1 002 | ×17 | 10,2 → 9,5 ms |
| 4 | 258 | 3 780 | ×14,6 | 10,7 → 11,8 ms |

Le batch est le levier le plus efficace : il multiplie le nombre de matchs
prédits par seconde sans dégrader la latence par requête, car le coût fixe
par appel (modèle et HTTP) est partagé entre 16 instances.

### Comparaison interplateformes à alimentation identique (secteur, B1)

Les valeurs viennent des campagnes Mac secteur et Intel Windows secteur.
Chaque ligne garde séparément les valeurs des deux machines; C1 et C4 sont
des conditions de charge côté client, pas une configuration de déploiement.

| Concurrence | Machine | Modèle seul p50 | Modèle serveur p50 | Framework médian | Transport médian | Overhead total (part) | API p50 | API p95 | API p99 | req/s | `api_ms − server_ms > 15 ms` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | Apple M5, secteur | 0,8362 ms | 0,8692 ms | 0,2182 ms | 0,6292 ms | 0,8481 ms (49,43 %) | 1,7186 ms | 2,0307 ms | 2,2963 ms | 556,5097 | 0/1 000 (0 %) |
| C1 | Intel Windows, secteur | 1,2971 ms | 3,4327 ms | 1,0481 ms | 5,3355 ms | 6,8926 ms (68,91 %) | 10,2153 ms | 32,7506 ms | 34,3342 ms | 59,2478 | 455/1 000 (45,50 %) |
| C4 | Apple M5, secteur | 0,8375 ms | 0,9148 ms | 2,3122 ms | 1,8203 ms | 3,9091 ms (79,37 %) | 5,0106 ms | 6,9602 ms | 7,8252 ms | 775,9405 | 0/1 000 (0 %) |
| C4 | Intel Windows, secteur | 1,3021 ms | 1,5176 ms | 3,6966 ms | 4,5631 ms | 9,2663 ms (85,49 %) | 10,7468 ms | 34,6041 ms | 41,0024 ms | 258,3846 | 312/1 000 (31,20 %) |

Le Mac secteur satisfait les deux cibles en C1/B1 (p95 ≤ 20 ms et débit
≥ 200 req/s), ce qui en fait la référence pertinente pour le prototype.
Windows secteur conserve la queue lente mesurée et ne satisfait pas ces
cibles séquentielles. Les écarts ne prouvent pas une cause OS : il s'agit
de deux machines et de deux systèmes distincts.

### Effet de l'alimentation, séparé par machine

| Mesure (B1) | Intel secteur | Intel batterie | Apple M5 secteur | Apple M5 batterie |
|---|---:|---:|---:|---:|
| Modèle seul p50, C1 | 1,2971 ms | 2,3481 ms | 0,8362 ms | 0,8332 ms |
| Débit C1 | 59,2478 req/s | 55,9878 req/s | 556,5097 req/s | 552,7132 req/s |
| Débit C4 | 258,3846 req/s | 178,8890 req/s | 775,9405 req/s | 752,3018 req/s |
| API p95, C1 | 32,7506 ms | 32,5964 ms | 2,0307 ms | 2,1356 ms |

Sur ces campagnes, le Mac montre peu de variation entre secteur et batterie.
Sur l'Intel, le débit C4 est inférieur sur batterie et le modèle seul p50
plus élevé, tandis que le p95 C1 reste proche. Ces écarts sont descriptifs
et non une attribution causale à l'alimentation. Voir les preuves
[Intel secteur](../results/evidence/benchmark_2026-12-17_secteur/),
[Intel batterie](../results/evidence/benchmark_2026-12-17_batterie/),
[Mac secteur](../results/evidence/benchmark_2026-12-17_mac_secteur/) et
[Mac batterie](../results/evidence/benchmark_2026-12-17_mac_batterie/);
figures : [Intel batterie](benchmark_overhead_batterie.svg) et
[Mac batterie](benchmark_overhead_mac_batterie.svg).

### Campagne Apple M5 sur batterie (comparaison d'alimentation)

Le 17/12, le même script et le même plan de 5 répétitions × 200 requêtes ont
été exécutés sur l'Apple M5 sur batterie (98 % au début). Cette campagne
complète la mesure secteur sur la même machine. Les dix fichiers JSON
confirment que serveur et benchmark ont utilisé le même artefact (SHA-256
vérifié), entraîné sur 15 890 lignes et 678 caractéristiques.

| C | B | Modèle seul p50 | Overhead service (part) | API p50 | API p95 | API p99 | Requêtes/s | RSS pic serveur |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,833 ms | 0,853 ms (50,18 %) | 1,695 ms | 2,136 ms | 2,450 ms | 552,7 | 173,97 MiB |
| 1 | 4 | 0,829 ms | 0,858 ms (50,32 %) | 1,704 ms | 1,884 ms | 2,198 ms | 565,1 | 173,97 MiB |
| 1 | 16 | 0,846 ms | 0,889 ms (50,86 %) | 1,747 ms | 1,899 ms | 2,074 ms | 554,7 | 173,97 MiB |
| 4 | 1 | 0,838 ms | 4,292 ms (80,42 %) | 5,337 ms | 7,161 ms | 8,033 ms | 752,3 | 173,98 MiB |
| 4 | 4 | 0,832 ms | 3,600 ms (79,54 %) | 4,526 ms | 6,242 ms | 6,895 ms | 834,9 | 173,98 MiB |
| 4 | 16 | 0,849 ms | 4,584 ms (80,86 %) | 5,631 ms | 6,878 ms | 7,338 ms | 725,3 | 174,09 MiB |

Sur C1/B1, l'Apple M5 sur batterie atteint les deux cibles : p95 2,1356 ms
(≤ 20 ms) et 552,7132 req/s (≥ 200). Les parts lentes Mac sont nulles sur
batterie (0/3 000 en C1 et C4 tous batches). Les détails et les mesures
brutes sont dans
[`benchmark_2026-12-17_mac_batterie/`](../results/evidence/benchmark_2026-12-17_mac_batterie/).

### Campagne de référence Apple M5 sur secteur

La campagne du 17/12 reprend le même plan de 5 répétitions × 200 requêtes,
avec l'Apple M5 branché sur secteur. Les 10 JSON confirment
`power.on_battery=false` et l'identité de l'artefact du serveur et du
benchmark : SHA-256 `502804cd…`, 15 890 lignes d'entraînement et 678
caractéristiques.

| C | B | Modèle seul p50 | Overhead service (part) | API p50 | API p95 | API p99 | Requêtes/s | RSS pic serveur |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,8362 ms | 0,8481 ms (49,43 %) | 1,7186 ms | 2,0307 ms | 2,2963 ms | 556,5097 | 172,86 MiB |
| 1 | 4 | 0,8306 ms | 0,8597 ms (49,71 %) | 1,7271 ms | 1,9014 ms | 2,1640 ms | 559,6323 | 172,88 MiB |
| 1 | 16 | 0,8485 ms | 0,8990 ms (50,56 %) | 1,7867 ms | 1,9584 ms | 2,1333 ms | 541,7036 | 172,88 MiB |
| 4 | 1 | 0,8375 ms | 3,9091 ms (79,37 %) | 5,0106 ms | 6,9602 ms | 7,8252 ms | 775,9405 | 172,88 MiB |
| 4 | 4 | 0,8298 ms | 3,7414 ms (78,65 %) | 4,7573 ms | 6,4601 ms | 6,9555 ms | 805,6472 | 172,88 MiB |
| 4 | 16 | 0,8509 ms | 4,2527 ms (79,24 %) | 5,4392 ms | 6,9620 ms | 7,4980 ms | 728,9023 | 172,92 MiB |

Cette campagne secteur sert de référence pour l'application développée sur
Mac : C1/B1 atteint p95 ≤ 20 ms et ≥ 200 req/s. Les mêmes critères ne sont
pas atteints par la campagne Intel Windows sur secteur. Les données détaillées
sont dans le [dossier Mac secteur](../results/evidence/benchmark_2026-12-17_mac_secteur/).

![Décomposition de l'overhead sur Apple M5, secteur](benchmark_overhead_mac.svg)

## 07. KPI et gates

| KPI | Cible | Apple M5, secteur (référence) | Intel Windows, secteur (comparaison) |
|---|---:|---|---|
| Latence API p95, C1/B1 | ≤ 20 ms | 2,0307 ms — **Atteint** | 32,7506 ms — **Non atteint** |
| Débit HTTP, C1/B1 | ≥ 200 req/s | 556,5097 req/s — **Atteint** | 59,2478 req/s — **Non atteint** |
| Balanced accuracy du modèle déployé | ≥ 55 % | 57,23 % — **Atteint** | 57,23 % — **Atteint** |
| Pic RSS serveur, C1/B1 | ≤ 256 MiB | 172,86 MiB — **Atteint** | 182,91 MiB — **Atteint** |
| Erreurs HTTP valides | ≤ 1 % | 0 % — **Atteint** | 0 % — **Atteint** |
| Overhead de service, C1/B1 (indicateur P10) | — | 0,8481 ms (49,43 %) | 6,8926 ms (68,91 %) |
| Débit HTTP, C4/B1 (indicateur) | — | 775,9405 req/s | 258,3846 req/s |
| Requêtes lentes `api_ms − server_ms > 15 ms`, C1/B1 (indicateur) | — | 0/1 000 (0 %) | 455/1 000 (45,50 %) |
| Taille de l'artefact (indicateur) | — | 17 473 octets | 17 473 octets |

*Cibles formalisées après la première campagne exploratoire ; elles ne sont
pas présentées comme préenregistrées et n'ont pas été modifiées après la
campagnes corrigées.

Les cibles « atteintes » annoncées le 16/12 provenaient du modèle de
démonstration; elles ont été retirées. Sur le modèle réel, l'Apple M5 secteur
satisfait les cibles C1/B1 et l'Intel Windows secteur ne les atteint pas.
Sur l'Intel, C4/B1 dépasse 200 req/s mais son p95 reste à 34,6041 ms; le
batching augmente surtout les instances traitées par seconde. La comparaison
à alimentation identique améliore l'équité, sans isoler causalement le
matériel ou le système d'exploitation.

- G0 Cadrage : **PARTIEL**, les cibles ont été formalisées après une campagne.
- G1 Baseline : **PASS**, artefact versionné avec provenance.
- G2 Profiling : **PASS**, mesures brutes par requête, décomposition de
  l'overhead, goulot identifié.
- G3 Variante : **PASS**, logistique vs forêt, batch, concurrence et
  alimentation.
- G4 Déploiement/tests : **PASS**
- G5 Monitoring : **PASS**
- G6 Décision finale : **PASS**, les cibles non atteintes sont analysées et
  la décision en tient compte.

## 08. Monitoring et reproductibilité

- `/health` : processus vivant
- `/health/ready` : modèle chargé et source du modèle
- `/model/info` : provenance du modèle servi (données, empreintes, taille, PID)
- `/metrics` : compteurs, erreurs HTTP 422 et latences modèle p50/p95/p99
- en-tête `x-server-time-ms` sur chaque réponse
- Scénario contrôlé : cinq requêtes invalides, taux d'erreur 100 %, alerte
  déclenchée ; [preuve](../results/evidence/monitoring_smoke.json)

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
| Tableau de mesures | [`summary.csv`](../results/evidence/benchmark_2026-12-17_secteur/summary.csv) et mesures brutes par requête dans [`results/evidence/benchmark_2026-12-17_secteur/`](../results/evidence/benchmark_2026-12-17_secteur/) |
| Schéma d'architecture | [`docs/architecture.md`](architecture.md) : flux logique, artefact, frontières de mesure, matériel |

## 10. Conclusion

### Quel est le principal goulot d'étranglement observé ?

Le calcul du modèle est négligeable : environ 8 multiplications-additions et
0,84 ms de modèle seul p50 sur le Mac, contre 1,30 ms sur Windows secteur.
Le coût autour de l'inférence domine. En C1/B1, l'overhead du service vaut
0,8481 ms (49,43 % de la latence) sur Mac secteur et 6,8926 ms (68,91 %) sur
Windows secteur; le transport/client seul représente 0,6292 ms contre
5,3355 ms. La queue de transport Windows est visible dans les deux états
d'alimentation, alors qu'elle n'apparaît pas dans les mesures Mac, mais sa
cause exacte n'est pas isolée. Sous C4, le CPU du service monte à 91,6–95,0 %
d'un cœur sur Mac et 71–83 % sur Windows : un seul worker Python devient le
goulot sous concurrence.

### Quel compromis accuracy / latence / mémoire / throughput avez-vous retenu ?

Nous gardons la régression logistique : 57,23 % de balanced accuracy,
un artefact de 17 473 octets, au plus 172,92 MiB de RSS sur le Mac secteur
et 0 % d'erreur HTTP valide. La référence Mac secteur atteint les cibles
C1/B1 (p95 2,0307 ms, 556,5097 req/s); la comparaison Intel Windows secteur
ne les atteint pas (32,7506 ms, 59,2478 req/s). Sur Windows, C4/B1 franchit
le débit (258,3846 req/s), mais pas le p95 (34,6041 ms). Le serveur cible
reste un worker Uvicorn servant l'artefact vérifié. C1/C4 et B1/B4/B16 sont
des conditions de charge côté clients, non une configuration à déployer.

### Pourquoi votre architecture est-elle préférable à l'alternative testée ?

La forêt aléatoire est moins précise sur ce split : 56,76 % de balanced
accuracy contre 57,23 %. Mesurée hors API sur la même machine (Apple M5),
son p50 d'inférence est environ 6,1 fois plus élevé, son pickle environ
16 300 fois plus volumineux (212 Mo contre 13 Ko), et son pic RSS passe de
178 à 606 MiB. Comme le coût par appel pèse déjà sur la latence et que le
serveur approche la saturation d'un cœur sous charge, la forêt alourdirait
précisément les goulots identifiés. Servir un artefact plutôt que
réentraîner au démarrage rend aussi le service reproductible (empreinte
vérifiée), indépendant du CSV, et environ 90 fois plus rapide à démarrer.

### Quelles métriques faudrait-il monitorer après déploiement ?

- **Latence :** latence API p50/p95/p99 et sa décomposition (modèle,
  framework via `x-server-time-ms`, transport), car c'est l'overhead qui
  domine.
- **Charge :** débit en requêtes/s et en instances/s, taille moyenne des
  batchs, CPU et RSS du processus, concurrence active.
- **Erreurs :** erreurs HTTP 422 et 5xx.
- **Machine :** état d'alimentation et fréquence effective du CPU, qui
  changent la latence du modèle d'un facteur 1,8.
- **Modèle :** provenance du modèle servi (`/model/info`), distribution des
  entrées (part de cartes ou de brawlers inconnus, ignorés en silence par le
  one-hot), taux de prédiction par classe et, dès que des résultats réels
  arrivent, la balanced accuracy.

### Quelle serait votre prochaine amélioration si vous aviez plus de temps ?

1. Isoler la queue de transport mesurée sur Windows en contrôlant le plan
   d'alimentation, le client HTTP keep-alive et les versions logicielles;
   la comparaison actuelle ne permet pas d'en identifier la cause.
2. Tester plusieurs workers Uvicorn et concurrence client 1/4/8, puis
   comparer débit, latence, CPU agrégé et RSS de l'arbre de processus.
3. Réduire le coût fixe par appel en encodant le one-hot directement en
   indices (8 colonnes actives) avant `LogisticRegression`.

**Décision finale :** conserver la régression logistique, servie comme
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
conteneur; dérive du modèle non calculée. L'image Docker fournie n'a pas été
construite ni testée.
