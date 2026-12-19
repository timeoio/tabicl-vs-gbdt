"""Définition des modèles comparés.

Principe : **tous les modèles sont utilisés avec les hyperparamètres par défaut
de leur librairie** (seuls ``random_state`` et ``n_jobs`` sont fixés). La question
posée est donc « out-of-the-box, sans tuning, qui fait le mieux ? » — ce n'est
*pas* une comparaison à budget de tuning égal (cf. README, limites).

Chaque modèle est encapsulé dans un ``Pipeline`` scikit-learn : le prétraitement
est donc ajusté uniquement sur le fold d'entraînement (pas de fuite).

Prétraitements :
- ``ordinal``  : catégorielles -> entiers, NaN conservés (arbres et TFM gèrent
  nativement les valeurs manquantes) ;
- ``linear``   : imputation + one-hot des catégorielles + standardisation des
  numériques (prétraitement standard pour un modèle linéaire).
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Famille de chaque modèle (sert aux figures et au résumé).
FAMILY = {
    "TabICL": "Foundation model",
    "TabPFN": "Foundation model",
    "XGBoost": "Gradient boosting",
    "LightGBM": "Gradient boosting",
    "RandomForest": "Baseline",
    "LogisticRegression": "Baseline",
    # Partie 2 : GBDT réglés par Optuna (CV imbriquée, cf. tuning.py)
    "XGBoost-tuned": "Gradient boosting",
    "LightGBM-tuned": "Gradient boosting",
}
TUNED_MODELS = ["XGBoost-tuned", "LightGBM-tuned"]
ALL_MODELS = [m for m in FAMILY if m not in TUNED_MODELS]  # partie 1 (défaut du script)


def _ordinal(cat_cols, num_cols) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ],
        sparse_threshold=0.0,
    )


def _linear(cat_cols, num_cols) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cat_cols,
            ),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ],
        sparse_threshold=0.0,
    )


def _estimator(name: str, seed: int, n_jobs: int, n_trials: int = 30, inner_splits: int = 3):
    if name in TUNED_MODELS:
        from .tuning import TunedGBDT

        lib = "xgboost" if name.startswith("XGBoost") else "lightgbm"
        return TunedGBDT(lib, n_trials=n_trials, inner_splits=inner_splits, random_state=seed,
                         n_jobs=n_jobs)
    if name == "TabICL":
        from tabicl import TabICLClassifier

        return TabICLClassifier(random_state=seed)
    if name == "TabPFN":
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, n_jobs=n_jobs, verbosity=0)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "LogisticRegression":
        # max_iter relevé uniquement pour garantir la convergence (pas un tuning).
        return LogisticRegression(max_iter=5000)
    raise ValueError(f"Modèle inconnu : {name}")


def build_model(name: str, cat_cols: list, num_cols: list, seed: int = 0, n_jobs: int = -1,
                **tuning) -> Pipeline:
    """``tuning`` : n_trials, inner_splits (modèles *-tuned uniquement)."""
    prep = _linear if name == "LogisticRegression" else _ordinal
    return Pipeline([("prep", prep(cat_cols, num_cols)),
                     ("model", _estimator(name, seed, n_jobs, **tuning))])


def check_available(name: str) -> str | None:
    """Fait un fit/predict minuscule. Sert (1) à vérifier qu'un modèle est
    utilisable (ex. TabPFN sans token de licence) et (2) de *warm-up* : le
    téléchargement / chargement initial du checkpoint n'est ainsi pas compté
    dans les temps mesurés. Retourne ``None`` si OK, sinon le message d'erreur."""
    import pandas as pd

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = (X["a"] > 0).astype(int).to_numpy()
    try:
        m = build_model(name, [], list(X.columns), n_trials=2)
        m.fit(X.iloc[:40], y[:40])
        m.predict_proba(X.iloc[40:])
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).splitlines()[0]}"
