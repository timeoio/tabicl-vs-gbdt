# Méthodologie et résultats détaillés

Ce document complète le [README](../README.md). Il détaille le protocole, les
tests statistiques et les résultats complets de chaque partie.

- [Partie 1 — modèles par défaut](#partie-1--tous-les-modèles-avec-leurs-réglages-par-défaut)
- [Partie 2 — GBDT réglés par Optuna](#partie-2--gbdt-réglés-par-optuna-face-à-tabicl-utilisé-tel-quel)
- [Partie 3 — TabPFN](#partie-3--tabpfn)
- [Méthodologie](#méthodologie) · [Reproduire](#reproduire) · [Limites](#limites) · [Références](#références)

## Partie 1 — Tous les modèles avec leurs réglages par défaut

Le protocole : 19 datasets OpenML, CV stratifiée 5 folds × 2 répétitions,
hyperparamètres par défaut, sur CPU (Apple M4). TabPFN a été évalué à part (voir plus bas). Tous les tableaux sont dans
[`results/summary.md`](../results/summary.md).

| Modèle | Rang moyen ↓ | ROC-AUC moyenne | Log-loss moyenne | Temps médian / fold |
|---|---|---|---|---|
| **TabICL** | **1.00** | **0.904** | **0.323** | 2.9 s |
| LightGBM | 3.16 | 0.875 | 0.443 | 0.33 s |
| Random Forest | 3.42 | 0.876 | 0.453 | 0.07 s |
| Régression logistique | 3.47 | 0.865 | 0.405 | 0.01 s |
| XGBoost | 3.95 | 0.871 | 0.465 | 0.05 s |

<p align="center"><img src="../results/figures/cd_diagram.png" width="720" alt="Diagramme de différence critique"></p>

1. **TabICL obtient la meilleure AUC moyenne sur les 19 datasets.** L'écart est
   significatif à l'échelle de la collection : test de Friedman, p = 3,5·10⁻⁸ ;
   tests de Wilcoxon contre chaque modèle, p < 10⁻⁴ après correction de Holm. Il
   reste significatif avec le test de Nemenyi, plus conservateur : l'écart de rang
   avec le deuxième modèle (2,16) dépasse la différence critique (1,40).
2. **Le gain est modeste en valeur absolue.** Il vaut en médiane +0,025 d'AUC
   face à LightGBM, de +0,001 (`car`, déjà saturé) à +0,076 (`kc1`).
3. **Dataset par dataset, la différence n'est pas toujours démontrable.** Face au
   meilleur GBDT de chaque dataset, le t-test corrigé de Nadeau–Bengio est
   significatif sur **12 datasets sur 19** (p < 0,05). Sur les 7 autres, soit
   l'AUC est déjà proche de 1 (`wdbc`, `breast-w`, `car`), soit la variance entre
   folds est trop forte (`ilpd`, `pc1`, `climate`, `qsar-biodeg`).
4. **Le prix est le temps de calcul.** Sur CPU, TabICL est environ 9 fois plus lent
   que LightGBM et environ 60 fois plus lent que XGBoost. Pour lui, la quasi-totalité
   du coût vient de `predict`, puisqu'il travaille par *in-context learning*.
5. **Les quatre autres modèles ne se départagent pas** (étendue des rangs
   inférieure à la CD). Avec ses paramètres par défaut, XGBoost arrive dernier,
   ce qui est cohérent avec des réglages par défaut peu adaptés aux petits jeux de
   données (`learning_rate=0.3`, pas d'*early stopping*). La régression
   logistique obtient une meilleure log-loss que les GBDT : leurs probabilités
   sont moins bien calibrées quand on les utilise tels quels.

<p align="center">
  <img src="../results/figures/delta_vs_gbdt.png" width="49%" alt="Écart TabICL - meilleur GBDT par dataset">
  <img src="../results/figures/time_vs_rank.png" width="49%" alt="Performance vs coût de calcul">
</p>

> **Ce que ces résultats permettent de dire.** Utilisé *tel quel*, sur des données
> tabulaires de moins de 5 000 lignes, TabICL classe mieux que XGBoost et LightGBM
> *utilisés tels quels*, au prix d'un calcul 10 à 60 fois plus lent qu'eux sur CPU.
>
> **Ce qu'ils ne permettent pas de dire.** Que les TFM battent des GBDT *réglés*
> (c'est l'objet de la partie 2), ni qu'ils font mieux sur de grands datasets
> (voir les [limites](#limites)).

## Partie 2 — GBDT réglés par Optuna face à TabICL utilisé tel quel

Le protocole : mêmes folds externes que la partie 1, puis pour chaque fold 50
essais Optuna évalués en CV interne à 3 folds (voir la
[méthodologie](#partie-2--tuning-des-gbdt-validation-croisée-imbriquée)). Tous
les tableaux sont dans
[`results/part2_tuning/summary.md`](../results/part2_tuning/summary.md).

| Modèle | Rang moyen ↓ | ROC-AUC moyenne | Log-loss moyenne |
|---|---|---|---|
| **TabICL** (défaut) | **1.11** | **0.904** | **0.323** |
| XGBoost réglé | 2.58 | 0.886 | 0.361 |
| LightGBM réglé | 2.95 | 0.886 | 0.364 |
| LightGBM (défaut) | 3.74 | 0.875 | 0.443 |
| XGBoost (défaut) | 4.63 | 0.871 | 0.465 |

<p align="center"><img src="../results/part2_tuning/figures/cd_diagram.png" width="720" alt="Diagramme de différence critique, partie 2"></p>

1. **Le tuning améliore nettement les GBDT**, surtout XGBoost : +0,008 d'AUC en
   médiane, mieux que le défaut sur 16 datasets sur 19 (Wilcoxon, p < 10⁻⁴).
   LightGBM gagne +0,006 en médiane (p = 0,014). Leur log-loss s'améliore
   fortement (de 0,44–0,47 à 0,36).
2. **L'écart avec TabICL diminue à peu près de moitié sans disparaître.** Face aux
   GBDT réglés, le gain médian de TabICL passe d'environ +0,025 à environ +0,014
   d'AUC. TabICL reste meilleur sur 18 datasets sur 19 (Wilcoxon + Holm,
   p < 10⁻⁴), et il reste séparé du deuxième selon le test de Nemenyi (écart de
   rang 1,47 > CD 1,40, donc de justesse).
3. **Dataset par dataset, la conclusion est plus nuancée.** Face au meilleur des
   quatre GBDT de chaque dataset (un choix fait *a posteriori*, donc favorable aux
   GBDT), l'avantage de TabICL n'est significatif que sur **8 datasets sur 19**
   (t-test corrigé). Le seul dataset où il est battu est le plus grand, `adult`
   (−0,002, non significatif). C'est cohérent avec l'idée que l'avantage des TFM
   se réduit quand n augmente, mais un seul point ne suffit pas à l'établir.
4. **Le tuning coûte cher.** Il faut environ 20 à 30 s par fold (médiane, sur 1
   thread), contre 0,05 à 0,3 s sans tuning. Sur les plus gros datasets, c'est
   bien davantage : environ 30 minutes par fold et par modèle sur
   `wine-quality-white` (6 classes, 4 900 lignes). TabICL prend environ 3 s par fold
   sur 10 threads. Les configurations de threads diffèrent, donc ces chiffres
   donnent des ordres de grandeur, pas un classement de vitesse.

<p align="center"><img src="../results/part2_tuning/figures/delta_vs_gbdt.png" width="60%" alt="Écart TabICL - meilleur GBDT réglé par dataset"></p>

> **En résumé.** Sur ces 19 datasets de moins de 5 000 lignes, TabICL utilisé tel
> quel garde un avantage statistiquement significatif sur XGBoost et LightGBM
> réglés par Optuna (50 essais). Cet avantage est petit, de l'ordre de 0,01 à
> 0,02 d'AUC, et il n'est démontrable dataset par dataset que dans environ la
> moitié des cas.

## Partie 3 — TabPFN

TabPFN (`tabpfn` 8.0.8, checkpoint v3, réglages par défaut) a été évalué
séparément, après l'obtention du token de licence. Il utilise exactement les
mêmes folds. Le rapport réunissant les 8 modèles se trouve dans
[`results/all/summary.md`](../results/all/summary.md).

| Modèle | Rang moyen (8 modèles) | ROC-AUC moyenne | Log-loss moyenne | Temps médian / fold |
|---|---|---|---|---|
| TabICL | 1,37 | 0,904 | 0,323 | 2,9 s |
| TabPFN | 1,84 | 0,902 | 0,325 | 4,2 s |
| XGBoost réglé | 4,11 | 0,886 | 0,361 | 29,7 s |
| LightGBM réglé | 4,47 | 0,886 | 0,364 | 21,8 s |

1. **TabPFN et TabICL font jeu égal en pratique.** L'écart médian est de +0,001
   d'AUC en faveur de TabICL (9 victoires, 8 égalités, 2 défaites). Le test de
   Wilcoxon donne p = 0,014, mais l'écart est négligeable et Nemenyi ne les
   sépare pas.
2. **TabPFN bat lui aussi les GBDT réglés.** Il fait mieux que XGBoost réglé et
   que LightGBM réglé sur 18 datasets sur 19 (+0,012 à +0,014 d'AUC en médiane,
   Wilcoxon + Holm, p = 0,0002).
3. **Le profil de coût est le même pour les deux** : 95 % du temps passe dans
   `predict`. Sur les jeux de 5 000 lignes, il faut environ 16 à 17 s
   d'inférence par fold, pour 1 000 lignes de test.
4. **La différence critique de Nemenyi devient large avec 8 modèles** (2,41
   rangs). Nemenyi ne sépare plus TabPFN de XGBoost réglé (écart de rang 2,26),
   alors que le Wilcoxon apparié les sépare nettement. Les rangs moyens sont donc
   à lire avec prudence.

---

## Méthodologie

### Datasets

19 jeux de données de classification issus d'[OpenML](https://www.openml.org),
pour la plupart tirés de la suite de référence
[OpenML-CC18](https://www.openml.org/s/99).

**Critère de sélection.** La sélection est faite **à la main**, ce n'est pas un
filtre systématique. J'ai visé des jeux de moins de 5 000 lignes environ, variés
en taille (de 270 à 5 000 lignes), en nombre de features (de 4 à 41), en type de
cible (binaire ou multi-classes) et en présence de variables catégorielles. Une
sélection manuelle peut introduire un biais : un filtre systématique sur
OpenML-CC18 serait plus solide (voir les limites).

Les datasets sont référencés par leur `data_id`,
un identifiant immuable : `diabetes` = 37, `credit-g` = 31, etc. La liste
complète se trouve dans [`tabbench/datasets.py`](../tabbench/datasets.py), et
`results/datasets.csv` donne pour chacun la taille, le nombre de features, la
part de features catégorielles, le déséquilibre des classes et le taux de
valeurs manquantes.

- 15 problèmes binaires et 4 multi-classes, de 270 à 5 000 lignes.
- Les jeux de plus de 5 000 lignes (`adult`, `phoneme`) sont **sous-échantillonnés
  de façon stratifiée à 5 000 lignes**, identiques pour tous les modèles.
- Les classes de moins de 10 exemples sont retirées (c'est le cas de
  `wine-quality-white`), car l'AUC *one-vs-rest* n'est pas définie sur un fold qui
  ne contient aucun exemple d'une classe. Ce retrait est consigné dans
  `results/datasets.csv`.

### Modèles

| Famille | Modèle | Prétraitement (ajusté sur le fold d'entraînement) |
|---|---|---|
| Foundation model | TabICL (`tabicl` 2.1.1, checkpoint `tabicl-classifier-v2-20260212`) | encodage ordinal des catégorielles, NaN conservés |
| Foundation model | TabPFN (`tabpfn` 8.0.8, checkpoint `tabpfn-v3-classifier-v3_default`) | idem (*nécessite un token, voir plus bas*) |
| Gradient boosting | XGBoost | idem |
| Gradient boosting | LightGBM | idem |
| Baseline | Random Forest | idem |
| Baseline | Régression logistique | imputation, one-hot, standardisation |

**Tous les modèles gardent les hyperparamètres par défaut de leur librairie.**
Seuls `random_state` et `n_jobs` sont fixés, ainsi que `max_iter` pour assurer la
convergence de la régression logistique. Ce choix est délibéré : il correspond à
la question posée. Il ne correspond pas à « chaque méthode à son meilleur
niveau » (voir les limites).

Le prétraitement est intégré dans un `Pipeline` scikit-learn. Il est donc ajusté
**uniquement sur les données d'entraînement de chaque fold**, sans fuite
d'information vers le test.

### Protocole d'évaluation

- **Validation croisée stratifiée répétée** : 5 folds × 2 répétitions, soit 10
  évaluations par couple (modèle, dataset).
- **Splits identiques pour tous les modèles**, ce qui permet des comparaisons
  appariées. La graine des modèles change d'une répétition à l'autre, afin de
  capter aussi la variance propre à chaque modèle.
- **Métriques** :
  - ROC-AUC, la métrique principale (*one-vs-rest*, moyenne macro en
    multi-classes) ;
  - log-loss, qui mesure la qualité des probabilités ;
  - accuracy et balanced accuracy, disponibles dans les CSV bruts.
- **Temps** : `fit` et `predict` sont chronométrés séparément. Avant toute mesure,
  chaque modèle passe par un *warm-up* sur un mini-jeu, pour que le téléchargement
  et le chargement du checkpoint ne soient pas comptés. Pour un TFM, l'essentiel
  du coût est dans `predict` : c'est pourquoi on compare la somme `fit + predict`.

### Partie 2 : tuning des GBDT (validation croisée imbriquée)

Les modèles `XGBoost-tuned` et `LightGBM-tuned` sont définis dans
[`tabbench/tuning.py`](../tabbench/tuning.py). Le protocole est le suivant :

- **Mêmes folds externes que la partie 1**, ce qui garde la comparaison appariée
  avec TabICL. Le script vérifie que les splits sont identiques.
- **Le tuning se fait à l'intérieur de chaque fold externe, sur son train
  uniquement** : CV stratifiée interne à 3 folds, puis 50 essais Optuna (sampler
  TPE, graine fixée) qui maximisent l'AUC interne. Le fold de test externe ne sert
  jamais à choisir les hyperparamètres.
- **Le nombre d'arbres est choisi par *early stopping*** (patience de 50) dans
  chaque fold interne. Le modèle final est ré-entraîné sur tout le train externe,
  avec le nombre moyen d'itérations retenu.
- **Le premier essai est la configuration par défaut de la librairie.** En CV
  interne, le tuning ne peut donc qu'égaler ou dépasser le défaut.
- **Espaces de recherche** : 7 hyperparamètres par modèle (learning rate,
  profondeur ou nombre de feuilles, régularisations, sous-échantillonnage),
  détaillés dans `tuning.py`. Pour chaque fold, la configuration retenue est
  enregistrée dans la colonne `tuning` des CSV.
- **Le temps de `fit` inclut tout le tuning**, soit 50 essais × 3 fits avec early
  stopping, puis le ré-entraînement final, avec 1 thread par fold et les 10 folds
  en parallèle.

### Tests statistiques

Le protocole suit [Demšar (2006)](https://jmlr.org/papers/v7/demsar06a.html), qui
fait référence pour comparer des classifieurs sur plusieurs datasets.

1. **Rangs moyens et test de Friedman.** Pour chaque dataset, on classe les
   modèles selon leur AUC moyenne, puis on fait la moyenne des rangs. Le test de
   Friedman vérifie si les rangs diffèrent plus que ce que le hasard expliquerait.
2. **Différence critique (CD) de Nemenyi.** Deux modèles dont l'écart de rang
   moyen est inférieur à la CD ne sont pas significativement différents
   (α = 0,05). Ce test est conservateur.
3. **Wilcoxon apparié avec correction de Holm.** On compare TabICL à chaque autre
   modèle, sur les AUC moyennes par dataset. La correction de Holm tient compte
   des comparaisons multiples.
4. **t-test corrigé de Nadeau & Bengio (2003), dataset par dataset.** Le t-test
   naïf sur les folds d'une CV est trop optimiste : les ensembles d'entraînement
   se recouvrent, donc les folds ne sont pas indépendants. La correction ajoute un
   terme `n_test / n_train` à la variance.

L'unité statistique est le **dataset**, pas le fold. Avec environ 19 datasets, la
puissance des tests est limitée : il faut lire l'absence de significativité comme
« on ne peut pas conclure », et non comme « les modèles sont équivalents ».

---

## Reproduire

```bash
git clone <url-du-repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt

# Partie 1 : modèles par défaut (~20 min sur Apple M4, 10 cœurs)
python run_benchmark.py      # télécharge les datasets OpenML, écrit results/raw/*.csv
python make_report.py        # tests statistiques, figures et results/summary.md

# Partie 2 : GBDT réglés par Optuna, 10 folds externes en parallèle (~2 h 30 sur 10 cœurs)
python run_benchmark.py --models XGBoost-tuned LightGBM-tuned --n-trials 50 \
    --n-jobs 1 --fold-jobs 10 --out results/part2_tuning
python make_report.py --results results results/part2_tuning \
    --models TabICL XGBoost LightGBM XGBoost-tuned LightGBM-tuned --out results/part2_tuning

# Rapport réunissant les 8 modèles (après le run TabPFN ci-dessous)
python make_report.py --results results results/part2_tuning results/tabpfn --out results/all
```

Options utiles :

```bash
python run_benchmark.py --datasets diabetes credit-g --models TabICL XGBoost   # sous-ensemble
python run_benchmark.py --n-splits 10 --n-repeats 3                            # CV plus fine
python run_benchmark.py --force                                                # recalcule tout
```

Les résultats sont mis en cache par dataset dans `results/raw/`. Un run
interrompu reprend donc là où il s'était arrêté.

**TabPFN** demande d'accepter une licence une seule fois. Pour cela, créer un
compte sur <https://ux.priorlabs.ai>, accepter la licence, puis :

```bash
export TABPFN_TOKEN="<votre clé>"      # ne jamais committer ce token
python run_benchmark.py --models TabPFN --out results/tabpfn
python make_report.py --results results results/tabpfn --out results/tabpfn
```

TabPFN doit écrire dans un dossier séparé (`--out`), car le cache est organisé
par dataset : dans `results/`, les datasets déjà calculés seraient sautés.

Sans token, TabPFN est automatiquement ignoré, et le fait est consigné dans
`results/run_info.json`.

---

## Structure du dépôt

```
.
├── tabbench/
│   ├── datasets.py      # suite OpenML (data_id figés), sous-échantillonnage stratifié
│   ├── models.py        # modèles + pipelines de prétraitement, warm-up
│   ├── evaluation.py    # CV stratifiée répétée, métriques, chronométrage
│   ├── tuning.py        # partie 2 : GBDT réglés par Optuna (CV imbriquée)
│   ├── stats.py         # Friedman, Nemenyi, Wilcoxon + Holm, t-test Nadeau–Bengio
│   └── plots.py         # diagramme CD, Δ par dataset, performance vs coût
├── run_benchmark.py     # point d'entrée : calcule les résultats bruts
├── make_report.py       # point d'entrée : stats, figures, résumé Markdown
├── results/
│   ├── raw/*.csv        # une ligne par (dataset, modèle, fold)
│   ├── datasets.csv     # caractéristiques des datasets utilisés
│   ├── run_info.json    # configuration, versions des librairies, matériel
│   ├── summary.md       # tableaux complets (partie 1)
│   ├── figures/
│   ├── part2_tuning/    # idem pour la partie 2 (raw/, summary.md, figures/)
│   ├── tabpfn/          # idem pour TabPFN
│   └── all/             # rapport réunissant les 8 modèles
└── docs/
    └── methodologie.md  # ce document
```

---

## Limites

Elles bornent ce que les résultats permettent de conclure.

1. **Tuning à budget modeste.** La partie 2 utilise 50 essais par fold. Les
   benchmarks de référence (TabArena par exemple) en utilisent environ 200, et
   ajoutent du *bagging* et des ensembles de configurations. Les GBDT de la
   partie 2 sont donc bien réglés, sans être à leur plafond. CatBoost, réputé
   très bon par défaut sur les petites données, n'est pas inclus. Enfin, TabICL
   n'est jamais réglé : on compare un TFM tel quel à des GBDT réglés.
2. **Taille limitée, et ce n'est pas le terrain de TabICL.** Les datasets font au
   plus 5 000 lignes. C'est le domaine revendiqué par TabPFNv2 (« jusqu'à 10 000
   lignes »). TabICL, lui, a été conçu pour passer à l'échelle (jusqu'à 500 000
   lignes selon ses auteurs). Ce benchmark teste donc TabICL sur le terrain de
   TabPFN, pas sur le sien, et ne dit rien des grands volumes.
3. **Peu de datasets.** Avec 19 datasets, les tests entre datasets ont une
   puissance faible. Les benchmarks de référence en utilisent de 50 à plus de 300
   (voir ci-dessous).
4. **Validation indirecte sur des benchmarks proches.** Les TFM sont pré-entraînés
   sur des données **synthétiques** : il n'y a donc pas de fuite directe des
   datasets testés. En revanche, leurs choix de conception (architecture, prior,
   prétraitement) ont pu être validés sur des benchmarks OpenML proches de
   ceux-ci, ce qui pourrait les avantager légèrement.
5. **CPU uniquement.** Les temps mesurés pour les TFM seraient bien plus faibles
   sur GPU. Les temps donnent des ordres de grandeur sur une machine donnée (voir
   `results/run_info.json`), pas une mesure absolue.
6. **Classification uniquement.** La régression n'est pas traitée.
7. **Les TFM ne sont pas réglés, mais ils ont des réglages.** L'asymétrie de la
   partie 2 est voulue, car les TFM ont peu d'hyperparamètres. Ils en ont
   pourtant quelques-uns : nombre d'estimateurs de l'ensemble, prétraitement,
   température. Les régler pourrait encore les améliorer un peu.
8. **Sélection manuelle des datasets** (voir plus haut). Une piste naturelle :
   reprendre tous les datasets d'OpenML-CC18 de moins de 5 000 lignes.

## Références

- Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR 7.
- Nadeau, C. & Bengio, Y. (2003). *Inference for the Generalization Error.* Machine Learning 52.
- Hollmann, N. et al. (2025). [*Accurate predictions on small data with a tabular foundation model*](https://www.nature.com/articles/s41586-024-08328-6) (TabPFN v2). Nature 637.
- Qu, J., Holzmüller, D., Varoquaux, G. & Le Morvan, M. (2025). [*TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*](https://arxiv.org/abs/2502.05564). ICML.
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS Datasets & Benchmarks.
- Bischl, B. et al. (2021). *OpenML Benchmarking Suites.* NeurIPS Datasets & Benchmarks.
- Benchmarks de plus grande ampleur : [TabArena](https://tabarena.ai), [TALENT](https://github.com/qile2000/LAMDA-TALENT).
