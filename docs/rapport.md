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

Deux machines ont servi. Les campagnes API sont comparées à titre descriptif,
mais les différences ne peuvent être attribuées au seul matériel ou système
d'exploitation, car l'Apple M5 a été mesuré sur batterie et l'Intel sur
secteur. L'état d'alimentation pendant l'évaluation de qualité du 16/12
n'est pas consigné dans ses métadonnées.

| | Qualité et variantes (16/12) | Campagne API de référence (17/12) | Campagne API complémentaire (17/12) |
|---|---|---|---|
| Machine | Apple M5, 10 CPU logiques, 16 GiB | Intel Core Ultra 7 155H (6 P + 8 E + 2 LP-E cœurs, 22 threads), 15,4 GiB | Apple M5, 10 CPU logiques, 16 GiB |
| OS / Python | macOS 27.0.1, Python 3.9.6 | Windows 11 (build 26300), Python 3.11.8 | macOS 27.3, Python 3.9.6 |
| Alimentation | non consignée | secteur (référence) | batterie (98 % au début de la campagne) |
| Périmètre | évaluation, logistique vs forêt (modèle seul) | modèle seul et API, batch × concurrence | modèle seul et API, même protocole |

- FastAPI 0.115.6, Uvicorn 0.34.0, scikit-learn 1.6.1, NumPy 2.0.2,
  joblib 1.4.2, Requests 2.32.3, psutil 6.1.1, Datasets 3.2.0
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
  versions, provenance des modèles) sont dans les JSON de
  [`results/evidence/benchmark_2026-12-17_secteur/`](../results/evidence/benchmark_2026-12-17_secteur/)
- La campagne M5 est documentée séparément dans
  [`results/evidence/benchmark_2026-12-17_mac/`](../results/evidence/benchmark_2026-12-17_mac/);
  elle a été détectée sur batterie et ne remplace donc pas une mesure Mac sur
  secteur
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
- la campagne de référence est faite sur secteur ; une campagne identique
  sur batterie, sur la même machine, sert à mesurer l'effet de l'alimentation.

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

**Variabilité.** En concurrence 1, les répétitions sont bimodales : la
latence p50 d’une répétition vaut 5 à 13 ms ou 20 à 26 ms. Dans les mesures
brutes, 42 % des requêtes C1 (29 % en C4) ont un overhead transport
supérieur à 15 ms, presque toujours autour de 25 ms. C'est ce mode lent qui
fixe le p95 vers 33 ms. Ce surcoût ne vient ni du modèle ni du framework
(`server_ms` reste stable) : il se situe entre le client et l'application
ASGI. Plusieurs causes ont été testées et écartées : l'échantillonnage
mémoire, le contenu de la requête, l'algorithme de Nagle (`TCP_NODELAY`
actif) et l'alimentation sur batterie, puisque la bimodalité persiste sur
secteur. Il reste attribué, sans preuve directe, à la gestion d'énergie et
d'ordonnancement de Windows quand le serveur est inactif entre deux
requêtes : c'est cohérent avec le ralentissement du modèle dans le serveur
en C1 décrit plus haut.

### 6. Batch contre requête unitaire

| Concurrence | B1 (instances/s) | B16 (instances/s) | Gain | Latence p50 B1 → B16 |
|---:|---:|---:|---:|---:|
| 1 | 59 | 1 002 | ×17 | 10,2 → 9,5 ms |
| 4 | 258 | 3 780 | ×14,6 | 10,7 → 11,8 ms |

Le batch est le levier le plus efficace : il multiplie le nombre de matchs
prédits par seconde sans dégrader la latence par requête, car le coût fixe
par appel (modèle et HTTP) est partagé entre 16 instances.

### Effet de l'alimentation (même machine, même protocole)

| Mesure (B1) | Batterie | Secteur | Effet |
|---|---:|---:|---:|
| Modèle seul p50 | 2,35 ms | 1,30 ms | ×1,8 plus rapide |
| C4 : débit | 179 req/s | 258 req/s | +44 % |
| C4 : latence API p50 | 19,2 ms | 10,7 ms | −44 % |
| C4 : overhead framework | 7,3 ms | 3,7 ms | −49 % |
| C1 : latence API p95 | 32,6 ms | 32,8 ms | inchangée |
| C1 : débit | 56 req/s | 59 req/s | inchangé |

Sur batterie, tout ce qui consomme du CPU ralentit environ de moitié : le
modèle, et le framework sous charge. La queue de latence en C1, elle, ne
change pas, ce qui confirme qu'elle n'est pas liée au calcul. Pour le
dimensionnement, il faut mesurer dans l'état d'alimentation de la cible :
un poste Edge sur batterie offrirait environ 30 % de débit en moins.
Les données sont dans
[`benchmark_2026-12-17_batterie/`](../results/evidence/benchmark_2026-12-17_batterie/),
et la figure dans [`benchmark_overhead_batterie.svg`](benchmark_overhead_batterie.svg).

### Campagne complémentaire Apple M5 (sur batterie)

Le 17/12, le même script et le même plan de 5 répétitions × 200 requêtes ont
été exécutés sur l'Apple M5. Le détecteur d'alimentation a signalé la
batterie (98 % au début); ces résultats sont donc une comparaison
complémentaire, pas une référence secteur. Les dix fichiers JSON confirment
que serveur et benchmark ont utilisé le même artefact (SHA-256 vérifié),
entraîné sur 15 890 lignes et 678 caractéristiques.

| C | B | Modèle seul p50 | Overhead service (part) | API p50 | API p95 | API p99 | Requêtes/s | RSS pic serveur |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,833 ms | 0,853 ms (50,18 %) | 1,695 ms | 2,136 ms | 2,450 ms | 552,7 | 173,97 MiB |
| 1 | 4 | 0,829 ms | 0,858 ms (50,32 %) | 1,704 ms | 1,884 ms | 2,198 ms | 565,1 | 173,97 MiB |
| 1 | 16 | 0,846 ms | 0,889 ms (50,86 %) | 1,747 ms | 1,899 ms | 2,074 ms | 554,7 | 173,97 MiB |
| 4 | 1 | 0,838 ms | 4,292 ms (80,42 %) | 5,337 ms | 7,161 ms | 8,033 ms | 752,3 | 173,98 MiB |
| 4 | 4 | 0,832 ms | 3,600 ms (79,54 %) | 4,526 ms | 6,242 ms | 6,895 ms | 834,9 | 173,98 MiB |
| 4 | 16 | 0,849 ms | 4,584 ms (80,86 %) | 5,631 ms | 6,878 ms | 7,338 ms | 725,3 | 174,09 MiB |

Sur C1/B1, l'Apple M5 sur batterie atteint les deux cibles : p95 2,136 ms
(≤ 20 ms) et 552,7 req/s (≥ 200). Pour la comparaison directe C1/B1,
l'overhead mesuré est de 0,853 ms (50,18 %), contre 6,893 ms (68,91 %) sur
l'Intel sur secteur; la latence du modèle seul est de 0,833 ms contre
1,297 ms. Les requêtes brutes montrent une queue où
`api_ms − server_ms > 15 ms` dans 0/1 000 requêtes Mac (0,0 %), contre
455/1 000 (45,5 %) sur Intel C1/B1. Sur tous les batches confondus, cette
part vaut 0/3 000 en Mac C1 et C4, contre 42,5 % en Intel C1 et 28,8 % en
Intel C4. La queue bimodale d'environ 25 ms est donc absente dans cette
campagne Mac, sans établir à elle seule une cause propre au système
d'exploitation : matériel et alimentation diffèrent. Les détails et les
requêtes brutes sont dans
[`benchmark_2026-12-17_mac/`](../results/evidence/benchmark_2026-12-17_mac/);
la figure de cette campagne est
![Décomposition de l'overhead sur Apple M5](benchmark_overhead_mac.svg).

## 07. KPI et gates

| KPI | Cible | Intel Windows, secteur (référence) | Apple M5, batterie (complément) |
|---|---:|---:|---:|
| Latence API p95, C1/B1 | ≤ 20 ms | 32,8 ms [31,7–33,2] — **Non atteint** | 2,136 ms — **Atteint sur batterie** |
| Débit HTTP, C1/B1 | ≥ 200 req/s | 59,2 req/s [45–67] — **Non atteint** | 552,7 req/s — **Atteint sur batterie** |
| Balanced accuracy du modèle déployé | ≥ 55 % | 57,23 % (même artefact et jeu) | 57,23 % (même artefact et jeu) |
| Pic RSS serveur, C1/B1 | ≤ 256 MiB | 182,9 MiB | 173,97 MiB |
| Erreurs HTTP valides | ≤ 1 % | 0 % sur 6 000 requêtes | 0 % sur 6 000 requêtes |
| Overhead de service, C1/B1 | indicateur | 6,893 ms (68,91 %) | 0,853 ms (50,18 %) |
| Requêtes avec `api_ms − server_ms > 15 ms`, C1/B1 | indicateur | 455/1 000 (45,5 %) | 0/1 000 (0 %) |

*Cibles formalisées après la première campagne exploratoire ; elles ne sont
pas présentées comme préenregistrées et n'ont pas été modifiées après la
campagne corrigée.

Les cibles « atteintes » annoncées le 16/12 provenaient du modèle de
démonstration; elles ont été retirées. Sur le modèle réel, la référence Intel
sur secteur ne satisfait pas les cibles C1/B1 : 32,8 ms p95 et 59,2 req/s.
L'Apple M5 mesuré sur batterie les satisfait largement (2,136 ms et
552,7 req/s), mais cette observation n'est pas une campagne Mac sur secteur.
Sur l'Intel, C4/B1 dépasse 200 req/s mais son p95 reste à 34,6 ms; le
batching augmente surtout les instances traitées par seconde. Ces résultats
restent séparés par machine et état d'alimentation; ils ne démontrent pas à
eux seuls un effet causal de l'OS.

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

Ce n'est pas le calcul du modèle : une prédiction ne fait qu'environ
8 multiplications-additions, et la latence du modèle ne bouge pas entre
1 et 16 instances. Le temps se perd dans les **coûts fixes par requête**.
Il y a d'abord le coût d'appel de scikit-learn (1,3 ms en boucle serrée,
3,4 ms dans un serveur peu chargé), puis l'overhead du service : 6,9 ms en
séquentiel, soit 69 % de la latence API, dont 5,3 ms de transport et de
client HTTP sur l'Intel Windows de référence. Sur le Mac mesuré sur batterie,
le coût modèle seul est 0,833 ms et l'overhead 0,853 ms (50,18 %). La queue
de latence (p95 vers 33 ms), liée à `api_ms − server_ms > 15 ms`, est observée
sur Windows (42,5 % des C1 et 28,8 % des C4, tous batches); aucune de ces
requêtes n'apparaît dans les 6 000 mesures Mac. La comparaison suggère un
effet de plateforme, mais matériel et alimentation étant différents, elle
ne l'isole pas. Sous concurrence, le CPU du serveur atteint jusqu'à 94,6 %
sur Mac C4/B4 et 83 % sur Windows C4/B16.

### Quel compromis accuracy / latence / mémoire / throughput avez-vous retenu ?

Nous gardons la régression logistique : 57,23 % de balanced accuracy,
17 Kio d'artefact, au plus 185 MiB de RSS serveur, 0 % d'erreur. En
requête unitaire séquentielle sur l'Intel secteur, elle ne tient ni la cible
de p95 (32,8 ms pour ≤ 20 ms) ni celle de débit (59,2 req/s pour ≥ 200).
L'Apple M5 atteint les deux cibles C1/B1 même sur batterie (p95 2,136 ms,
552,7 req/s). Pour le prototype développé sur le Mac, la configuration
candidate est donc un worker Uvicorn, concurrence 1, batch 1; la mesure
secteur reste à faire avant d'en faire une référence. Sur Windows, C4/B1
franchit le débit avec 258 req/s mais son p95 reste à 34,6 ms. Le batching
sert jusqu'à 11 605 instances/s sur le Mac C4/B16, sans être nécessaire pour
la cible interactive actuelle.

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

1. Identifier la cause du mode lent d'environ 25 ms : refaire la campagne en
   plan d'alimentation « Performances élevées », avec un client à
   connexions persistantes (keep-alive), puis mesurer aussi le Mac branché
   sur secteur pour comparer des états d'alimentation identiques.
2. Tester plusieurs workers Uvicorn : le serveur approche la saturation d'un
   seul cœur sur 16 sous concurrence 4.
3. Réduire le coût fixe par appel en encodant le one-hot directement en
   indices (8 colonnes actives) avant `LogisticRegression`.

**Décision finale :** conserver la régression logistique, servie comme
artefact versionné par une API FastAPI CPU, et exposer la concurrence et le
batching aux clients. Sur le Mac M5 mesuré sur batterie, C1/B1 satisfait les
cibles de latence et de débit; c'est la configuration candidate pour le
prototype. La référence Windows secteur échoue ces deux KPI en C1/B1 et
présente une queue de transport absente de la campagne Mac. Une mesure Mac sur
secteur est nécessaire avant une conclusion définitive sur la machine cible.

**Limites :** échantillon de 20 000 éléments obtenu par mélange borné, et
non tirage global ; un seul holdout sur une saison ; queue de latence
bimodale Windows non expliquée avec certitude ; comparaison inter-machines
entre Apple M5 sur batterie et Intel Windows sur secteur, sans campagne M5
sur secteur ; mesures hors conteneur ; dérive du modèle non calculée.
