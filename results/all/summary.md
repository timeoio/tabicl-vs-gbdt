# Résultats

- `results` : TabICL, XGBoost, LightGBM, RandomForest, LogisticRegression — 5-fold x 2 répétitions, max 5000 lignes, graine 0 ; ignorés : {'TabPFN': 'TabPFNLicenseError: TabPFN requires a one-time license acceptance to download'}
- `results/part2_tuning` : XGBoost-tuned, LightGBM-tuned — 5-fold x 2 répétitions, max 5000 lignes, graine 0, Optuna 50 essais, CV interne 3 folds ; ignorés : aucun
- `results/tabpfn` : TabPFN — 5-fold x 2 répétitions, max 5000 lignes, graine 0 ; ignorés : aucun
- Modèles analysés : LightGBM, LightGBM-tuned, LogisticRegression, RandomForest, TabICL, TabPFN, XGBoost, XGBoost-tuned
- Datasets analysés : 19 (exclus faute de résultats complets : aucun) ; runs en erreur : 0
- Matériel : macOS-15.5-arm64-arm-64bit, 10 cœurs, torch device = cpu

## Classement global

| model | rang moyen | roc_auc moyen | log_loss moyen | temps médian fit+predict (s) |
|---|---|---|---|---|
| TabICL | 1.368 | 0.904 | 0.323 | 2.916 |
| TabPFN | 1.842 | 0.902 | 0.325 | 4.246 |
| XGBoost-tuned | 4.105 | 0.886 | 0.361 | 29.733 |
| LightGBM-tuned | 4.474 | 0.886 | 0.364 | 21.798 |
| LightGBM | 5.684 | 0.875 | 0.443 | 0.326 |
| LogisticRegression | 5.737 | 0.865 | 0.405 | 0.008 |
| RandomForest | 6.000 | 0.876 | 0.453 | 0.073 |
| XGBoost | 6.789 | 0.871 | 0.465 | 0.048 |

Test de Friedman : χ² = 86.93, p = 5.3e-16. Différence critique de Nemenyi (α = 0.05) : CD = 2.41 rang.

## TabICL vs chaque modèle (Wilcoxon apparié sur les datasets, correction de Holm)

| vs | median_diff | mean_diff | wins | ties | losses | p_wilcoxon | p_holm |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.0252 | 0.0286 | 18 | 1 | 0 | <1e-4 | <1e-4 |
| LightGBM-tuned | 0.0139 | 0.0183 | 18 | 0 | 1 | <1e-4 | <1e-4 |
| LogisticRegression | 0.0141 | 0.0388 | 18 | 1 | 0 | <1e-4 | <1e-4 |
| RandomForest | 0.0204 | 0.0279 | 19 | 0 | 0 | <1e-4 | <1e-4 |
| TabPFN | 0.0009 | 0.0020 | 9 | 8 | 2 | 0.0141 | 0.0141 |
| XGBoost | 0.0289 | 0.0333 | 19 | 0 | 0 | <1e-4 | <1e-4 |
| XGBoost-tuned | 0.0145 | 0.0179 | 18 | 0 | 1 | <1e-4 | <1e-4 |

## Effet du tuning Optuna (réglé vs défaut, Wilcoxon apparié sur les datasets)

| reference | vs | median_diff | mean_diff | wins | ties | losses | p_wilcoxon | fit médian défaut (s) | fit médian réglé (s) |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM-tuned | LightGBM | 0.0057 | 0.0103 | 12 | 4 | 3 | 0.0141 | 0.3238 | 21.7912 |
| XGBoost-tuned | XGBoost | 0.0077 | 0.0154 | 16 | 2 | 1 | <1e-4 | 0.0475 | 29.7258 |

## TabICL vs meilleur GBDT, par dataset (t-test corrigé de Nadeau–Bengio)

| dataset | best_gbdt | diff | std | p_corrected | n_used |
|---|---|---|---|---|---|
| heart-statlog | XGBoost-tuned | 0.0231 | 0.0164 | 0.0420 | 270 |
| climate | LightGBM-tuned | 0.0145 | 0.0097 | 0.0315 | 540 |
| wdbc | XGBoost-tuned | 0.0024 | 0.0020 | 0.0761 | 569 |
| ilpd | LightGBM | 0.0275 | 0.0242 | 0.0872 | 583 |
| australian | LightGBM-tuned | 0.0031 | 0.0097 | 0.5959 | 690 |
| breast-w | XGBoost-tuned | 0.0030 | 0.0020 | 0.0341 | 699 |
| blood-transfusion | LightGBM-tuned | 0.0201 | 0.0265 | 0.2314 | 748 |
| diabetes | LightGBM-tuned | 0.0064 | 0.0097 | 0.2924 | 768 |
| vehicle | XGBoost-tuned | 0.0447 | 0.0077 | <1e-4 | 846 |
| credit-g | XGBoost-tuned | 0.0080 | 0.0110 | 0.2492 | 1000 |
| qsar-biodeg | XGBoost-tuned | 0.0088 | 0.0067 | 0.0546 | 1055 |
| pc1 | LightGBM | 0.0275 | 0.0243 | 0.0876 | 1109 |
| pc4 | XGBoost-tuned | 0.0145 | 0.0112 | 0.0572 | 1458 |
| cmc | LightGBM-tuned | 0.0088 | 0.0046 | 0.0102 | 1473 |
| car | LightGBM | 0.0006 | 0.0017 | 0.5882 | 1728 |
| kc1 | XGBoost-tuned | 0.0419 | 0.0124 | 0.0003 | 2109 |
| wine-quality-white | LightGBM-tuned | 0.0383 | 0.0178 | 0.0054 | 4893 |
| phoneme | LightGBM-tuned | 0.0139 | 0.0044 | 0.0005 | 5000 |
| adult | XGBoost-tuned | -0.0023 | 0.0036 | 0.3145 | 5000 |

## roc_auc par dataset (moyenne ± écart-type sur les folds, trié par taille)

| dataset | TabICL | TabPFN | XGBoost-tuned | LightGBM-tuned | LightGBM | LogisticRegression | RandomForest | XGBoost |
|---|---|---|---|---|---|---|---|---|
| heart-statlog | 0.914 ± 0.033 | 0.915 ± 0.036 | 0.891 ± 0.031 | 0.885 ± 0.038 | 0.887 ± 0.037 | 0.906 ± 0.035 | 0.896 ± 0.036 | 0.874 ± 0.033 |
| climate | 0.965 ± 0.039 | 0.962 ± 0.035 | 0.944 ± 0.033 | 0.95 ± 0.035 | 0.944 ± 0.039 | 0.959 ± 0.041 | 0.915 ± 0.046 | 0.946 ± 0.038 |
| wdbc | 0.997 ± 0.003 | 0.997 ± 0.003 | 0.994 ± 0.004 | 0.994 ± 0.005 | 0.994 ± 0.006 | 0.995 ± 0.005 | 0.991 ± 0.007 | 0.994 ± 0.005 |
| ilpd | 0.777 ± 0.034 | 0.764 ± 0.032 | 0.737 ± 0.036 | 0.733 ± 0.034 | 0.75 ± 0.039 | 0.746 ± 0.032 | 0.751 ± 0.042 | 0.722 ± 0.029 |
| australian | 0.94 ± 0.021 | 0.94 ± 0.02 | 0.934 ± 0.025 | 0.936 ± 0.023 | 0.926 ± 0.022 | 0.925 ± 0.027 | 0.93 ± 0.02 | 0.927 ± 0.021 |
| breast-w | 0.995 ± 0.003 | 0.994 ± 0.003 | 0.992 ± 0.005 | 0.992 ± 0.005 | 0.992 ± 0.005 | 0.994 ± 0.003 | 0.991 ± 0.007 | 0.989 ± 0.006 |
| blood-transfusion | 0.755 ± 0.034 | 0.754 ± 0.037 | 0.73 ± 0.044 | 0.735 ± 0.053 | 0.702 ± 0.047 | 0.752 ± 0.032 | 0.683 ± 0.054 | 0.696 ± 0.039 |
| diabetes | 0.842 ± 0.03 | 0.843 ± 0.033 | 0.834 ± 0.031 | 0.835 ± 0.03 | 0.798 ± 0.032 | 0.833 ± 0.03 | 0.822 ± 0.03 | 0.786 ± 0.039 |
| vehicle | 0.98 ± 0.005 | 0.979 ± 0.004 | 0.936 ± 0.007 | 0.933 ± 0.005 | 0.931 ± 0.007 | 0.942 ± 0.014 | 0.928 ± 0.007 | 0.93 ± 0.006 |
| credit-g | 0.803 ± 0.036 | 0.796 ± 0.041 | 0.795 ± 0.038 | 0.791 ± 0.038 | 0.777 ± 0.035 | 0.79 ± 0.037 | 0.789 ± 0.039 | 0.774 ± 0.033 |
| qsar-biodeg | 0.943 ± 0.013 | 0.942 ± 0.014 | 0.934 ± 0.016 | 0.931 ± 0.017 | 0.931 ± 0.018 | 0.925 ± 0.011 | 0.932 ± 0.016 | 0.927 ± 0.019 |
| pc1 | 0.899 ± 0.044 | 0.895 ± 0.047 | 0.871 ± 0.058 | 0.863 ± 0.058 | 0.872 ± 0.042 | 0.828 ± 0.044 | 0.861 ± 0.048 | 0.866 ± 0.056 |
| pc4 | 0.961 ± 0.014 | 0.96 ± 0.016 | 0.946 ± 0.015 | 0.946 ± 0.013 | 0.944 ± 0.016 | 0.917 ± 0.017 | 0.94 ± 0.017 | 0.94 ± 0.018 |
| cmc | 0.754 ± 0.018 | 0.753 ± 0.015 | 0.744 ± 0.017 | 0.746 ± 0.017 | 0.705 ± 0.018 | 0.696 ± 0.017 | 0.697 ± 0.014 | 0.704 ± 0.018 |
| car | 1.0 ± 0.0 | 1.0 ± 0.0 | 0.999 ± 0.003 | 0.999 ± 0.004 | 0.999 ± 0.002 | 0.989 ± 0.003 | 0.998 ± 0.001 | 0.998 ± 0.004 |
| kc1 | 0.852 ± 0.025 | 0.849 ± 0.028 | 0.81 ± 0.027 | 0.81 ± 0.026 | 0.777 ± 0.032 | 0.798 ± 0.028 | 0.816 ± 0.028 | 0.774 ± 0.028 |
| wine-quality-white | 0.909 ± 0.009 | 0.906 ± 0.012 | 0.867 ± 0.021 | 0.871 ± 0.019 | 0.845 ± 0.018 | 0.724 ± 0.024 | 0.854 ± 0.016 | 0.839 ± 0.022 |
| phoneme | 0.975 ± 0.004 | 0.977 ± 0.005 | 0.959 ± 0.006 | 0.961 ± 0.006 | 0.952 ± 0.006 | 0.813 ± 0.016 | 0.96 ± 0.005 | 0.954 ± 0.006 |
| adult | 0.914 ± 0.008 | 0.909 ± 0.01 | 0.917 ± 0.007 | 0.916 ± 0.008 | 0.906 ± 0.007 | 0.905 ± 0.011 | 0.889 ± 0.009 | 0.9 ± 0.008 |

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
