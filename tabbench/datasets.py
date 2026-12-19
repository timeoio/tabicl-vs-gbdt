"""Chargement des datasets OpenML.

Les datasets sont référencés par leur ``data_id`` OpenML (identifiant immuable),
et non par leur nom : un nom peut pointer vers plusieurs versions, un ``data_id``
désigne toujours exactement le même fichier.

Le prétraitement fait ici est volontairement *minimal* et indépendant du split :
- aucune imputation ni encodage des features (ils sont faits dans chaque fold,
  sur le train uniquement, cf. ``models.py``) ;
- la cible est encodée en entiers 0..K-1 (aucune fuite possible : c'est la cible) ;
- les classes trop rares pour une CV stratifiée sont retirées (documenté) ;
- les gros datasets sont sous-échantillonnés de façon stratifiée.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

DATA_HOME = "data/openml"

# name -> OpenML data_id. Majoritairement issus de la suite OpenML-CC18,
# choisis pour couvrir petits/moyens n, binaire/multi-classes, avec/sans catégorielles.
SUITE: dict[str, int] = {
    # --- binaires, n < 1000
    "heart-statlog": 53,
    "climate": 40994,
    "wdbc": 1510,
    "ilpd": 1480,
    "australian": 40981,
    "breast-w": 15,
    "blood-transfusion": 1464,
    "diabetes": 37,
    # --- binaires, 1000 <= n
    "credit-g": 31,
    "qsar-biodeg": 1494,
    "pc1": 1068,
    "pc4": 1049,
    "kc1": 1067,
    "phoneme": 1489,
    "adult": 1590,  # 48 842 lignes -> sous-échantillonné
    # --- multi-classes
    "vehicle": 54,
    "cmc": 23,
    "car": 40975,
    "wine-quality-white": 40498,
}


@dataclass
class Dataset:
    name: str
    openml_id: int
    X: pd.DataFrame
    y: np.ndarray
    cat_cols: list[str]
    num_cols: list[str]
    n_original: int
    notes: list[str]

    @property
    def n_classes(self) -> int:
        return int(len(np.unique(self.y)))

    def describe(self) -> dict:
        return {
            "dataset": self.name,
            "openml_id": self.openml_id,
            "n_original": self.n_original,
            "n_used": len(self.y),
            "n_features": self.X.shape[1],
            "n_categorical": len(self.cat_cols),
            "n_classes": self.n_classes,
            "minority_frac": round(float(np.bincount(self.y).min() / len(self.y)), 3),
            "missing_frac": round(float(self.X.isna().mean().mean()), 4),
            "notes": "; ".join(self.notes),
        }


def load_dataset(
    name: str,
    max_samples: int | None = 5000,
    min_class_count: int = 10,
    seed: int = 0,
) -> Dataset:
    """Charge un dataset de la suite et le rend prêt pour la CV."""
    openml_id = SUITE[name]
    bunch = fetch_openml(data_id=openml_id, as_frame=True, parser="auto", data_home=DATA_HOME)
    X: pd.DataFrame = bunch.data.copy()
    y_raw = bunch.target.astype(str)
    n_original = len(y_raw)
    notes: list[str] = []

    # Colonnes catégorielles : dtype category/object/bool. Les colonnes object sont
    # converties en category pour que l'encodeur les traite proprement.
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Classes trop rares : impossibles à stratifier proprement et rendent l'AUC OvR
    # indéfinie sur certains folds -> on les retire et on le documente.
    counts = y_raw.value_counts()
    rare = counts[counts < min_class_count].index.tolist()
    if rare:
        keep = ~y_raw.isin(rare)
        X, y_raw = X.loc[keep], y_raw.loc[keep]
        notes.append(f"classes retirées (<{min_class_count} ex.) : {sorted(rare)}")

    y = pd.Categorical(y_raw).codes.astype(np.int64)
    X = X.reset_index(drop=True)

    if max_samples is not None and len(y) > max_samples:
        X, _, y, _ = train_test_split(
            X, y, train_size=max_samples, stratify=y, random_state=seed
        )
        X = X.reset_index(drop=True)
        notes.append(f"sous-échantillonnage stratifié {n_original} -> {max_samples}")

    return Dataset(name, openml_id, X, np.asarray(y), cat_cols, num_cols, n_original, notes)
