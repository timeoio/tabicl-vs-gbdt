# TabICL et TabPFN face au gradient boosting : un petit benchmark

**TL;DR.** Sur 19 jeux de données de classification de moins de 5 000 lignes,
les deux *foundation models* tabulaires **TabICL** et **TabPFN**, utilisés sans
aucun réglage, terminent premier et deuxième, quasiment à égalité. Ils battent
XGBoost et LightGBM **même quand ces derniers sont réglés par Optuna** : +0,014
d'AUC en médiane, meilleurs sur 18 datasets sur 19 (Wilcoxon, p < 10⁻⁴). Le prix
est une **inférence lourde**. Sur CPU, il faut environ 3 à 4 s par fold, et jusqu'à
environ 17 s sur 5 000 lignes, contre quelques millisecondes pour un GBDT. Le
GBDT, lui, paie au moment du tuning : de 20 à 30 s par fold en médiane, et
jusqu'à environ 30 minutes par fold sur le plus gros jeu multi-classes.

Point de départ : une interview de chercheurs de l'Inria (équipe SODA) qui
présentaient TabICL. J'ai voulu vérifier par moi-même ce que valent ces modèles.

**À noter :** TabICL ([Qu et al., ICML 2025](https://arxiv.org/abs/2502.05564))
a été conçu pour **passer à l'échelle**, jusqu'à 500 000 lignes selon ses auteurs.
La promesse « meilleur que le boosting sur les petits jeux de données » est
plutôt celle de TabPFNv2, annoncé excellent jusqu'à 10 000 lignes
([Hollmann et al., Nature 2025](https://www.nature.com/articles/s41586-024-08328-6)).
Avec des jeux de 5 000 lignes au plus, ce benchmark teste donc les deux modèles
sur le terrain de TabPFN, pas sur celui de TabICL.

## Résultats

| Modèle | Réglage | Rang moyen (1 = meilleur) | ROC-AUC moyenne | Temps médian par fold (fit + predict) |
|---|---|---|---|---|
| **TabICL** | défaut | **1,37** | **0,904** | 2,9 s |
| **TabPFN** | défaut | 1,84 | 0,902 | 4,2 s |
| XGBoost | Optuna, 50 essais | 4,11 | 0,886 | 29,7 s |
| LightGBM | Optuna, 50 essais | 4,47 | 0,886 | 21,8 s |
| LightGBM | défaut | 5,68 | 0,875 | 0,33 s |
| Régression logistique | défaut | 5,74 | 0,865 | 0,01 s |
| Random Forest | défaut | 6,00 | 0,876 | 0,07 s |
| XGBoost | défaut | 6,79 | 0,871 | 0,05 s |

<p align="center"><img src="results/all/figures/cd_diagram.png" width="720" alt="Rangs moyens des 8 modèles et différence critique de Nemenyi"></p>

- **TabICL et TabPFN font jeu égal en pratique.** L'écart médian est de +0,001
  d'AUC en faveur de TabICL (9 victoires, 8 égalités, 2 défaites). Le test de
  Wilcoxon le juge significatif (p = 0,014), mais l'écart est négligeable, et le
  test de Nemenyi ne les sépare pas.
- **Le tuning aide les GBDT sans combler l'écart.** Optuna leur apporte +0,006 à
  +0,008 d'AUC en médiane, ce qui réduit l'écart avec TabICL d'environ moitié.
  Dataset par dataset, l'avantage de TabICL sur le meilleur GBDT n'est
  significatif que sur 8 datasets sur 19 (t-test corrigé de Nadeau–Bengio).
  Sur le plus grand, `adult`, il est même battu, de très peu (−0,002, non
  significatif).
- **Les deux familles ne paient pas au même moment.** Pour les *foundation
  models*, 95 % du temps passe dans `predict`, puisque tout le jeu
  d'entraînement est relu à chaque prédiction. Pour les GBDT réglés, presque tout
  passe dans `fit`, c'est-à-dire dans le tuning.
- **Avec 19 datasets, la différence critique de Nemenyi est large** (2,41 rangs
  pour 8 modèles). Il ne faut donc pas surinterpréter les rangs. Par exemple,
  Nemenyi ne sépare pas TabPFN de XGBoost réglé, alors que le test de Wilcoxon
  apparié les sépare nettement (p = 0,0002).

Tous les chiffres sont dans [`results/all/summary.md`](results/all/summary.md).
Le détail du protocole est dans [`docs/methodologie.md`](docs/methodologie.md).

## Protocole

- **Données** : 19 jeux de données de classification issus d'OpenML, pour la
  plupart tirés de [OpenML-CC18](https://www.openml.org/s/99) : 15 binaires et
  4 multi-classes, de 270 à 5 000 lignes. Les jeux plus gros (`adult`,
  `phoneme`) sont sous-échantillonnés de façon stratifiée à 5 000 lignes.
  **La sélection est faite à la main**, pour varier la taille, le nombre de
  features, le type de cible et la présence de variables catégorielles. Ce n'est
  pas un filtre systématique. La liste, avec les identifiants OpenML, se trouve
  dans [`tabbench/datasets.py`](tabbench/datasets.py).
- **Évaluation** : validation croisée stratifiée répétée, 5 folds × 2 répétitions,
  avec **les mêmes splits pour tous les modèles**. Le prétraitement est ajusté
  dans chaque fold, sur le train uniquement. La métrique est la ROC-AUC
  (*one-vs-rest*, moyenne macro pour les 4 jeux multi-classes).
- **Tuning imbriqué** : pour chaque fold externe, une validation croisée interne
  à 3 folds est faite sur le train seul. Optuna (sampler TPE) y lance 50 essais,
  avec *early stopping* sur le nombre d'arbres, et le premier essai est la
  configuration par défaut. Le fold de test externe ne sert jamais au choix des
  hyperparamètres.
- **Tests statistiques** :
  - Friedman puis Nemenyi (diagramme de différence critique) ;
  - Wilcoxon apparié sur les datasets, avec correction de Holm ;
  - t-test corrigé de Nadeau–Bengio pour les comparaisons dataset par dataset.
- **Reproductibilité** :
  - graine 0 ;
  - versions figées dans [`requirements.txt`](requirements.txt) : TabICL 2.1.1
    (checkpoint v2), TabPFN 8.0.8 (checkpoint v3), XGBoost 3.2.0, LightGBM 4.6.0,
    scikit-learn 1.7.2, Optuna 5.1.0, Python 3.10 ;
  - tous les calculs tournent sur CPU, sur un Apple M4 à 10 cœurs.

## Limites

- **Terrain de TabPFN, pas de TabICL.** Les datasets font au plus 5 000 lignes :
  ce benchmark ne dit rien des grands volumes.
- **Datasets choisis à la main.** Un filtre systématique (par exemple tous les
  jeux d'OpenML-CC18 de moins de 5 000 lignes) serait plus solide.
- **Tuning modeste.** Les GBDT ont 50 essais par fold, et CatBoost n'est pas
  inclus. À l'inverse, les *foundation models* ne sont pas réglés du tout, alors
  qu'ils ont quelques réglages (taille de l'ensemble, prétraitement).
- **Pas de fuite directe, mais une proximité possible.** Les *foundation models*
  sont pré-entraînés sur des données synthétiques. Leurs choix de conception ont
  toutefois pu être validés sur des benchmarks OpenML proches de ceux-ci.
- **Temps indicatifs.** Les *foundation models* tournent sur 10 threads, les GBDT
  réglés sur 1 thread par fold, avec 10 folds en parallèle. Les temps sont donc
  des ordres de grandeur, pas un classement de vitesse.

## Le relancer

```bash
pip install -r requirements.txt

python run_benchmark.py      # manche 1 : modèles par défaut (environ 20 min)
python run_benchmark.py --models XGBoost-tuned LightGBM-tuned --n-trials 50 \
    --n-jobs 1 --fold-jobs 10 --out results/part2_tuning      # environ 2 h 30
python run_benchmark.py --models TabPFN --out results/tabpfn   # demande TABPFN_TOKEN

python make_report.py --results results results/part2_tuning results/tabpfn --out results/all
```

Le token TabPFN est gratuit, sur <https://ux.priorlabs.ai>. Les détails sont dans
[`docs/methodologie.md`](docs/methodologie.md#reproduire).

## Organisation

```
tabbench/          code : datasets, modèles, évaluation, tuning, tests statistiques, figures
run_benchmark.py   lance les calculs (un CSV par dataset dans <out>/raw/)
make_report.py     tests statistiques, tableaux et figures
results/           résultats bruts et rapports (results/all/ = les 8 modèles réunis)
docs/              méthodologie et résultats détaillés
```

Licence MIT.
