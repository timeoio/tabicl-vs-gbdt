"""Protocole d'évaluation : validation croisée stratifiée répétée.

Pour chaque dataset, on utilise ``RepeatedStratifiedKFold`` (par défaut 5 folds
x 2 répétitions = 10 évaluations). **Tous les modèles voient exactement les mêmes
splits** (même graine), ce qui permet des comparaisons appariées.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .datasets import Dataset
from .models import build_model


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> dict:
    labels = np.arange(n_classes)
    proba = np.clip(proba, 1e-15, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    if n_classes == 2:
        auc = roc_auc_score(y_true, proba[:, 1])
    else:
        auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels)
    y_pred = proba.argmax(axis=1)
    return {
        "roc_auc": auc,
        "log_loss": log_loss(y_true, proba, labels=labels),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def _run_fold(ds: Dataset, model_names, fold, tr, te, n_splits, seed, n_jobs, tuning) -> list[dict]:
    X_tr, X_te = ds.X.iloc[tr], ds.X.iloc[te]
    y_tr, y_te = ds.y[tr], ds.y[te]
    repeat = fold // n_splits
    rows = []
    for name in model_names:
        # La graine du modèle varie avec la répétition : on capture aussi la
        # variance due à l'aléa interne du modèle, pas seulement celle du split.
        model = build_model(name, ds.cat_cols, ds.num_cols, seed=seed + repeat, n_jobs=n_jobs, **tuning)
        row = {"dataset": ds.name, "model": name, "fold": fold, "repeat": repeat,
               "n_train": len(tr), "n_test": len(te)}
        try:
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            t1 = time.perf_counter()
            proba = model.predict_proba(X_te)
            t2 = time.perf_counter()
            row.update(compute_metrics(y_te, np.asarray(proba), ds.n_classes))
            row.update({"fit_time": t1 - t0, "predict_time": t2 - t1, "error": ""})
            est = model.named_steps["model"]
            if hasattr(est, "best_params_"):  # modèles réglés : on garde la trace du tuning
                row["tuning"] = json.dumps({
                    **est.best_params_, "n_estimators": est.best_n_estimators_,
                    "inner_auc": round(est.inner_score_, 5),
                    "inner_auc_default": round(est.default_inner_score_, 5)})
        except Exception as e:  # noqa: BLE001
            row.update({"error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"})
        rows.append(row)
    return rows


def evaluate_dataset(
    ds: Dataset,
    model_names: list[str],
    n_splits: int = 5,
    n_repeats: int = 2,
    seed: int = 0,
    n_jobs: int = -1,
    fold_jobs: int = 1,
    log=print,
    **tuning,
) -> pd.DataFrame:
    """Évalue ``model_names`` sur ``ds``.

    ``fold_jobs > 1`` exécute les folds externes en parallèle (utile pour les
    modèles réglés, coûteux ; il faut alors ``n_jobs=1`` pour ne pas sur-souscrire
    les cœurs). Les splits sont identiques quel que soit ``fold_jobs``."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    folds = list(enumerate(cv.split(ds.X, ds.y)))
    args = (n_splits, seed, n_jobs, tuning)
    if fold_jobs == 1:
        rows = []
        for fold, (tr, te) in folds:
            rows += _run_fold(ds, model_names, fold, tr, te, *args)
            log(f"    fold {fold + 1}/{len(folds)} ok")
    else:
        from joblib import Parallel, delayed

        out = Parallel(n_jobs=fold_jobs)(
            delayed(_run_fold)(ds, model_names, fold, tr, te, *args) for fold, (tr, te) in folds)
        rows = [r for fold_rows in out for r in fold_rows]
    for r in rows:
        if r.get("error"):
            log(f"    [!] {r['model']} fold {r['fold']} : {r['error']}")
    return pd.DataFrame(rows)
