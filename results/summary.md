# Résultats

- `results` : TabICL, XGBoost, LightGBM, RandomForest, LogisticRegression — 5-fold x 2 répétitions, max 5000 lignes, graine 0 ; ignorés : {'TabPFN': 'TabPFNLicenseError: TabPFN requires a one-time license acceptance to download'}
- Modèles analysés : LightGBM, LogisticRegression, RandomForest, TabICL, XGBoost
- Datasets analysés : 19 (exclus faute de résultats complets : aucun) ; runs en erreur : 0
- Matériel : macOS-15.5-arm64-arm-64bit, 10 cœurs, torch device = cpu

## Classement global

| model | rang moyen | roc_auc moyen | log_loss moyen | temps médian fit+predict (s) |
|---|---|---|---|---|
| TabICL | 1.000 | 0.904 | 0.323 | 2.916 |
| LightGBM | 3.158 | 0.875 | 0.443 | 0.326 |
| RandomForest | 3.421 | 0.876 | 0.453 | 0.073 |
| LogisticRegression | 3.474 | 0.865 | 0.405 | 0.008 |
| XGBoost | 3.947 | 0.871 | 0.465 | 0.048 |

Test de Friedman : χ² = 40.46, p = 3.5e-08. Différence critique de Nemenyi (α = 0.05) : CD = 1.40 rang.

## TabICL vs chaque modèle (Wilcoxon apparié sur les datasets, correction de Holm)

| vs | median_diff | mean_diff | wins | ties | losses | p_wilcoxon | p_holm |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.0252 | 0.0286 | 18 | 1 | 0 | <1e-4 | <1e-4 |
| LogisticRegression | 0.0141 | 0.0388 | 18 | 1 | 0 | <1e-4 | <1e-4 |
| RandomForest | 0.0204 | 0.0279 | 19 | 0 | 0 | <1e-4 | <1e-4 |
| XGBoost | 0.0289 | 0.0333 | 19 | 0 | 0 | <1e-4 | <1e-4 |

## TabICL vs meilleur GBDT, par dataset (t-test corrigé de Nadeau–Bengio)

| dataset | best_gbdt | diff | std | p_corrected | n_used |
|---|---|---|---|---|---|
| heart-statlog | LightGBM | 0.0268 | 0.0179 | 0.0320 | 270 |
| climate | XGBoost | 0.0187 | 0.0197 | 0.1440 | 540 |
| wdbc | XGBoost | 0.0025 | 0.0021 | 0.0742 | 569 |
| ilpd | LightGBM | 0.0275 | 0.0242 | 0.0872 | 583 |
| australian | XGBoost | 0.0130 | 0.0060 | 0.0052 | 690 |
| breast-w | LightGBM | 0.0030 | 0.0029 | 0.1131 | 699 |
| blood-transfusion | LightGBM | 0.0522 | 0.0205 | 0.0019 | 748 |
| diabetes | LightGBM | 0.0438 | 0.0214 | 0.0071 | 768 |
| vehicle | LightGBM | 0.0497 | 0.0078 | <1e-4 | 846 |
| credit-g | LightGBM | 0.0253 | 0.0145 | 0.0163 | 1000 |
| qsar-biodeg | LightGBM | 0.0114 | 0.0090 | 0.0595 | 1055 |
| pc1 | LightGBM | 0.0275 | 0.0243 | 0.0876 | 1109 |
| pc4 | LightGBM | 0.0173 | 0.0110 | 0.0257 | 1458 |
| cmc | LightGBM | 0.0494 | 0.0137 | 0.0002 | 1473 |
| car | LightGBM | 0.0006 | 0.0017 | 0.5882 | 1728 |
| kc1 | LightGBM | 0.0757 | 0.0220 | 0.0003 | 2109 |
| wine-quality-white | LightGBM | 0.0644 | 0.0164 | <1e-4 | 4893 |
| phoneme | XGBoost | 0.0209 | 0.0047 | <1e-4 | 5000 |
| adult | LightGBM | 0.0086 | 0.0043 | 0.0083 | 5000 |

## roc_auc par dataset (moyenne ± écart-type sur les folds, trié par taille)

| dataset | TabICL | LightGBM | RandomForest | LogisticRegression | XGBoost |
|---|---|---|---|---|---|
| heart-statlog | 0.914 ± 0.033 | 0.887 ± 0.037 | 0.896 ± 0.036 | 0.906 ± 0.035 | 0.874 ± 0.033 |
| climate | 0.965 ± 0.039 | 0.944 ± 0.039 | 0.915 ± 0.046 | 0.959 ± 0.041 | 0.946 ± 0.038 |
| wdbc | 0.997 ± 0.003 | 0.994 ± 0.006 | 0.991 ± 0.007 | 0.995 ± 0.005 | 0.994 ± 0.005 |
| ilpd | 0.777 ± 0.034 | 0.75 ± 0.039 | 0.751 ± 0.042 | 0.746 ± 0.032 | 0.722 ± 0.029 |
| australian | 0.94 ± 0.021 | 0.926 ± 0.022 | 0.93 ± 0.02 | 0.925 ± 0.027 | 0.927 ± 0.021 |
| breast-w | 0.995 ± 0.003 | 0.992 ± 0.005 | 0.991 ± 0.007 | 0.994 ± 0.003 | 0.989 ± 0.006 |
| blood-transfusion | 0.755 ± 0.034 | 0.702 ± 0.047 | 0.683 ± 0.054 | 0.752 ± 0.032 | 0.696 ± 0.039 |
| diabetes | 0.842 ± 0.03 | 0.798 ± 0.032 | 0.822 ± 0.03 | 0.833 ± 0.03 | 0.786 ± 0.039 |
| vehicle | 0.98 ± 0.005 | 0.931 ± 0.007 | 0.928 ± 0.007 | 0.942 ± 0.014 | 0.93 ± 0.006 |
| credit-g | 0.803 ± 0.036 | 0.777 ± 0.035 | 0.789 ± 0.039 | 0.79 ± 0.037 | 0.774 ± 0.033 |
| qsar-biodeg | 0.943 ± 0.013 | 0.931 ± 0.018 | 0.932 ± 0.016 | 0.925 ± 0.011 | 0.927 ± 0.019 |
| pc1 | 0.899 ± 0.044 | 0.872 ± 0.042 | 0.861 ± 0.048 | 0.828 ± 0.044 | 0.866 ± 0.056 |
| pc4 | 0.961 ± 0.014 | 0.944 ± 0.016 | 0.94 ± 0.017 | 0.917 ± 0.017 | 0.94 ± 0.018 |
| cmc | 0.754 ± 0.018 | 0.705 ± 0.018 | 0.697 ± 0.014 | 0.696 ± 0.017 | 0.704 ± 0.018 |
| car | 1.0 ± 0.0 | 0.999 ± 0.002 | 0.998 ± 0.001 | 0.989 ± 0.003 | 0.998 ± 0.004 |
| kc1 | 0.852 ± 0.025 | 0.777 ± 0.032 | 0.816 ± 0.028 | 0.798 ± 0.028 | 0.774 ± 0.028 |
| wine-quality-white | 0.909 ± 0.009 | 0.845 ± 0.018 | 0.854 ± 0.016 | 0.724 ± 0.024 | 0.839 ± 0.022 |
| phoneme | 0.975 ± 0.004 | 0.952 ± 0.006 | 0.96 ± 0.005 | 0.813 ± 0.016 | 0.954 ± 0.006 |
| adult | 0.914 ± 0.008 | 0.906 ± 0.007 | 0.889 ± 0.009 | 0.905 ± 0.011 | 0.9 ± 0.008 |

## Datasets

| dataset | openml_id | n_original | n_used | n_features | n_categorical | n_classes | minority_frac | missing_frac | notes |
|---|---|---|---|---|---|---|---|---|---|
| heart-statlog | 53 | 270 | 270 | 13 | 0 | 2 | 0.444 | 0.000 |  |
| climate | 40994 | 540 | 540 | 18 | 0 | 2 | 0.085 | 0.000 |  |
| wdbc | 1510 | 569 | 569 | 30 | 0 | 2 | 0.373 | 0.000 |  |
| ilpd | 1480 | 583 | 583 | 10 | 1 | 2 | 0.286 | 0.000 |  |
| australian | 40981 | 690 | 690 | 14 | 8 | 2 | 0.445 | 0.000 |  |
| breast-w | 15 | 699 | 699 | 9 | 0 | 2 | 0.345 | 0.003 |  |
| blood-transfusion | 1464 | 748 | 748 | 4 | 0 | 2 | 0.238 | 0.000 |  |
| diabetes | 37 | 768 | 768 | 8 | 0 | 2 | 0.349 | 0.000 |  |
| credit-g | 31 | 1000 | 1000 | 20 | 13 | 2 | 0.300 | 0.000 |  |
| qsar-biodeg | 1494 | 1055 | 1055 | 41 | 0 | 2 | 0.337 | 0.000 |  |
| pc1 | 1068 | 1109 | 1109 | 21 | 0 | 2 | 0.069 | 0.000 |  |
| pc4 | 1049 | 1458 | 1458 | 37 | 0 | 2 | 0.122 | 0.000 |  |
| kc1 | 1067 | 2109 | 2109 | 21 | 0 | 2 | 0.155 | 0.000 |  |
| phoneme | 1489 | 5404 | 5000 | 5 | 0 | 2 | 0.293 | 0.000 | sous-échantillonnage stratifié 5404 -> 5000 |
| adult | 1590 | 48842 | 5000 | 14 | 8 | 2 | 0.239 | 0.009 | sous-échantillonnage stratifié 48842 -> 5000 |
| vehicle | 54 | 846 | 846 | 18 | 0 | 4 | 0.235 | 0.000 |  |
| cmc | 23 | 1473 | 1473 | 9 | 7 | 3 | 0.226 | 0.000 |  |
| car | 40975 | 1728 | 1728 | 6 | 6 | 4 | 0.038 | 0.000 |  |
| wine-quality-white | 40498 | 4898 | 4893 | 11 | 0 | 6 | 0.004 | 0.000 | classes retirées (<10 ex.) : ['7'] |
