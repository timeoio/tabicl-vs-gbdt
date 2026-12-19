"""Figures (PNG statiques, pensées pour être lues dans le README GitHub)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import FAMILY
from .stats import average_ranks, corrected_ttest, mean_matrix, nemenyi_cd

FAMILY_COLOR = {"Foundation model": "#257de0", "Gradient boosting": "#f47230", "Baseline": "#8a8a8a"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
})


def cd_diagram(df: pd.DataFrame, path: str, metric: str = "roc_auc") -> None:
    """Diagramme de différence critique (Demšar, 2006)."""
    ranks = average_ranks(df, metric)
    k, n = len(ranks), mean_matrix(df, metric).shape[0]
    cd = nemenyi_cd(k, n)
    lo, hi = 1, k

    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.32 * k))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(-((k + 1) // 2 * 0.55 + 0.4), 1.7)
    ax.axis("off")
    ax.hlines(0, lo, hi, color=INK2, lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, 0, 0.12, color=INK2, lw=1)
        ax.text(r, 0.25, str(r), ha="center", va="bottom", color=INK2)
    # barre CD
    ax.hlines(1.2, lo, lo + cd, color=INK, lw=1.5)
    ax.vlines([lo, lo + cd], 1.1, 1.3, color=INK, lw=1.5)
    ax.text(lo + cd / 2, 1.35, f"CD = {cd:.2f}", ha="center", va="bottom", color=INK)

    half = (k + 1) // 2
    for i, (name, r) in enumerate(ranks.items()):
        left = i < half
        y = -(i + 1) * 0.55 if left else -(k - i) * 0.55
        x_text = lo - 0.25 if left else hi + 0.25
        c = FAMILY_COLOR[FAMILY.get(name, "Baseline")]
        ax.plot([r, r, x_text], [0, y, y], color=c, lw=1.5)
        ax.plot(r, 0, "o", color=c, ms=5, zorder=3)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{name} ({r:.2f})",
                ha="right" if left else "left", va="center", color=INK)

    # cliques : groupes maximaux dont l'étendue de rangs < CD
    vals = ranks.to_numpy()
    cliques = []
    for i in range(k):
        j = max(j for j in range(i, k) if vals[j] - vals[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for t, (i, j) in enumerate(cliques):
        y = -0.18 - 0.14 * t
        ax.hlines(y, vals[i] - 0.03, vals[j] + 0.03, color=INK, lw=3)

    ax.set_title(f"Rangs moyens ({metric}, {n} datasets) — barre noire : pas de différence significative",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def delta_vs_gbdt(df: pd.DataFrame, info: pd.DataFrame, path: str, reference: str = "TabICL",
                  metric: str = "roc_auc") -> pd.DataFrame:
    """Δ métrique (référence − meilleur GBDT du dataset), datasets triés par taille.
    Choisir le meilleur GBDT *a posteriori* avantage les GBDT : c'est un choix conservateur."""
    m = mean_matrix(df, metric)
    gbdt = [c for c in m.columns if FAMILY.get(c) == "Gradient boosting"]
    best = m[gbdt].idxmax(axis=1)
    rows = []
    for ds, other in best.items():
        tt = corrected_ttest(df[df["dataset"] == ds], reference, other, metric).iloc[0]
        d = df[df["dataset"] == ds].pivot(index="fold", columns="model", values=metric)
        diff = d[reference] - d[other]
        rows.append({"dataset": ds, "best_gbdt": other, "diff": diff.mean(), "std": diff.std(ddof=1),
                     "p_corrected": tt["p_value"]})
    out = pd.DataFrame(rows).merge(info[["dataset", "n_used"]], on="dataset").sort_values("n_used")

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(out) + 1.2))
    y = np.arange(len(out))
    sig = out["p_corrected"] < 0.05
    col = np.where(sig, FAMILY_COLOR["Foundation model"], "#b5b5b5")
    ax.axvline(0, color=INK2, lw=1)
    ax.errorbar(out["diff"], y, xerr=out["std"], fmt="none", ecolor=col, elinewidth=1.5, capsize=0)
    ax.scatter(out["diff"], y, c=col, s=40, zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, [f"{d}  (n={n})" for d, n in zip(out["dataset"], out["n_used"])])
    ax.set_xlabel(f"Δ {metric} ({reference} − meilleur GBDT), moyenne ± 1 écart-type sur les folds")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], c=FAMILY_COLOR["Foundation model"], s=40, label="p < 0.05 (t-test corrigé Nadeau–Bengio)")
    ax.scatter([], [], c="#b5b5b5", s=40, label="non significatif")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    ax.set_title(f"{reference} vs meilleur GBDT, par dataset (trié par taille)", loc="left", pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def time_vs_rank(df: pd.DataFrame, path: str, metric: str = "roc_auc") -> None:
    """Compromis performance / coût : rang moyen vs temps total médian (fit + predict)."""
    ranks = average_ranks(df, metric)
    t = (df["fit_time"] + df["predict_time"]).groupby(df["model"]).median()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in ranks.index:
        fam = FAMILY.get(name, "Baseline")
        ax.scatter(t[name], ranks[name], s=70, color=FAMILY_COLOR[fam], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(name, (t[name], ranks[name]), xytext=(7, 4), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Temps médian par fold, fit + predict (s, échelle log)")
    ax.set_ylabel("Rang moyen (1 = meilleur)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for fam, c in FAMILY_COLOR.items():
        if any(FAMILY.get(m) == fam for m in ranks.index):
            ax.scatter([], [], color=c, s=50, label=fam)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Performance vs coût de calcul", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
