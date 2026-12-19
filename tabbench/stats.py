"""Analyse statistique des résultats.

Deux niveaux, deux outils (cf. README, section « Méthodologie ») :

1. **Entre datasets** — Demšar (2006), *Statistical Comparisons of Classifiers over
   Multiple Data Sets*, JMLR 7 :
   - rangs moyens + test de Friedman ;
   - différence critique (CD) de Nemenyi ;
   - tests de Wilcoxon appariés (modèle de référence vs chaque autre), avec
     correction de Holm pour les comparaisons multiples.

2. **Dans un dataset** — t-test corrigé pour CV répétée, Nadeau & Bengio (2003),
   *Inference for the Generalization Error*, Machine Learning 52. Le t-test naïf sur
   les folds est trop optimiste car les folds partagent des données d'entraînement ;
   la correction gonfle la variance du terme ``n_test / n_train``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

HIGHER_IS_BETTER = {"roc_auc": True, "accuracy": True, "balanced_accuracy": True, "log_loss": False}

# Valeurs critiques q_alpha (alpha = 0.05) du test de Nemenyi, Demšar (2006), table 5a.
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les runs en erreur, puis les datasets où un modèle n'a pas tous ses
    folds (comparaison sur cas complets uniquement — sinon les rangs sont biaisés)."""
    ok = df[df["error"].fillna("") == ""]
    expected = ok.groupby("dataset")["fold"].nunique()
    counts = ok.groupby(["dataset", "model"])["fold"].nunique().unstack()
    models = counts.columns[counts.notna().any()]
    complete = counts[models].eq(expected, axis=0).all(axis=1)
    return ok[ok["dataset"].isin(complete[complete].index)]


def per_dataset(df: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """Moyenne et écart-type sur les folds, pour chaque (dataset, modèle)."""
    return df.groupby(["dataset", "model"])[metric].agg(["mean", "std"]).reset_index()


def mean_matrix(df: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """Matrice datasets x modèles des moyennes sur folds."""
    return df.groupby(["dataset", "model"])[metric].mean().unstack()


def average_ranks(df: pd.DataFrame, metric: str = "roc_auc") -> pd.Series:
    """Rang moyen (1 = meilleur), ex-aequo -> rang moyen."""
    m = mean_matrix(df, metric)
    ranks = m.rank(axis=1, ascending=not HIGHER_IS_BETTER[metric], method="average")
    return ranks.mean().sort_values()


def friedman(df: pd.DataFrame, metric: str = "roc_auc") -> dict:
    m = mean_matrix(df, metric)
    stat, p = stats.friedmanchisquare(*[m[c].to_numpy() for c in m.columns])
    return {"statistic": float(stat), "p_value": float(p), "n_datasets": m.shape[0], "n_models": m.shape[1]}


def nemenyi_cd(n_models: int, n_datasets: int) -> float:
    q = NEMENYI_Q05[n_models]
    return q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets))


def holm(pvals: list[float]) -> list[float]:
    """Correction de Holm–Bonferroni (p-values ajustées)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def pairwise_vs_reference(df: pd.DataFrame, reference: str, metric: str = "roc_auc", tie_tol: float = 1e-3) -> pd.DataFrame:
    """Wilcoxon signé apparié (sur les moyennes par dataset) : référence vs chaque modèle.

    ``tie_tol`` : écart absolu en dessous duquel on compte une égalité dans le
    décompte victoires/égalités/défaites (le test de Wilcoxon, lui, utilise les
    écarts bruts)."""
    m = mean_matrix(df, metric)
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    rows = []
    for other in [c for c in m.columns if c != reference]:
        d = sign * (m[reference] - m[other])
        try:
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue
        except ValueError:
            p = np.nan
        rows.append({
            "reference": reference, "vs": other,
            "median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)),
            "wins": int((d > tie_tol).sum()), "ties": int((d.abs() <= tie_tol).sum()),
            "losses": int((d < -tie_tol).sum()), "p_wilcoxon": float(p),
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_wilcoxon"].fillna(1.0).tolist())
    return out


def corrected_ttest(df: pd.DataFrame, a: str, b: str, metric: str = "roc_auc") -> pd.DataFrame:
    """t-test corrigé de Nadeau & Bengio, par dataset, pour la différence a - b.

    t = mean(d) / sqrt( (1/J + n_test/n_train) * var(d) ),  ddl = J - 1
    avec J = nombre total d'évaluations (k folds x r répétitions)."""
    rows = []
    for ds, g in df[df["model"].isin([a, b])].groupby("dataset"):
        p = g.pivot(index="fold", columns="model", values=metric).dropna()
        d = (p[a] - p[b]).to_numpy()
        J = len(d)
        ratio = g["n_test"].mean() / g["n_train"].mean()
        var = d.var(ddof=1)
        if var == 0:
            t, pv = np.nan, 1.0
        else:
            t = d.mean() / np.sqrt((1.0 / J + ratio) * var)
            pv = 2 * stats.t.sf(abs(t), df=J - 1)
        rows.append({"dataset": ds, "diff": d.mean(), "t": t, "p_value": pv})
    return pd.DataFrame(rows)
