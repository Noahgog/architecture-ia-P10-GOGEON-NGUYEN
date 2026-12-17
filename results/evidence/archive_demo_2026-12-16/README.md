# Archive — campagne API du 16/12/2026 (non représentative)

Ces fichiers sont conservés pour la traçabilité, mais **ne doivent pas être
utilisés comme preuves de performance**.

Leurs métadonnées (`data_path`) montrent que le serveur et le benchmark
utilisaient `data/brawlstars_ranked_sample.csv`, l'échantillon pédagogique de
12 lignes (78 caractéristiques après one-hot), et non le jeu de 19 863 lignes
(678 caractéristiques) sur lequel la qualité du modèle a été évaluée. Les
latences, débits et RSS mesurés ici correspondent donc à un modèle différent
du modèle décrit dans le rapport.

Corrections apportées le 17/12/2026 :

- l'API sert un artefact versionné (`artifacts/model.joblib`) entraîné sur le
  jeu de 20 000 entrées et dont l'empreinte est vérifiée au chargement ;
- `scripts/benchmark.py` interroge `/model/info` et refuse de mesurer si le
  serveur et le benchmark n'utilisent pas le même modèle, ou si le modèle
  servi est un modèle de démonstration (moins de 1 000 lignes) ;
- les campagnes corrigées sont dans [`../benchmark_2026-12-17_mac_secteur/`](../benchmark_2026-12-17_mac_secteur/)
  (référence) et les dossiers `benchmark_2026-12-17_*` voisins.
