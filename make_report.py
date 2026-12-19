"""Agrège les résultats bruts, lance les tests statistiques, produit les figures
et un résumé Markdown.

    # Partie 1 (modèles par défaut) -> results/summary.md
    python make_report.py

    # Partie 2 (GBDT réglés) : fusionne les deux dossiers, sorties dans results/part2_tuning
    python make_report.py --results results results/part2_tuning \
        --models TabICL XGBoost LightGBM XGBoost-tuned LightGBM-tuned --out results/part2_tuning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tabbench import plots
from tabbench.stats import average_ranks, clean, friedman, mean_matrix, nemenyi_cd, pairwise_vs_reference


def fmt_p(df: pd.DataFrame) -> pd.DataFrame:
    """Affiche les p-values lisiblement (« <1e-4 » plutôt que « 0.0000 »)."""
    d = df.copy()
    for c in [c for c in d.columns if c.startswith("p_")]:
        d[c] = d[c].map(lambda v: "<1e-4" if v < 1e-4 else f"{v:.4f}")
    return d


def fmt_table(df: pd.DataFrame, floatfmt: str = ".3f", index: bool = True) -> str:
    """DataFrame -> tableau Markdown (sans dépendance à `tabulate`)."""
    d = df.reset_index() if index else df

    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else format(v, floatfmt)
        return str(v)

    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"], help="dossier(s) de résultats à fusionner")
    ap.add_argument("--models", nargs="+", default=None, help="restreindre l'analyse à ces modèles")
    ap.add_argument("--out", default=None, help="dossier de sortie (défaut : le premier de --results)")
    ap.add_argument("--reference", default="TabICL")
    ap.add_argument("--metric", default="roc_auc")
    args = ap.parse_args()

    dirs = [Path(r) for r in args.results]
    res = Path(args.out) if args.out else dirs[0]
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.concat([pd.read_csv(p) for d in dirs for p in sorted((d / "raw").glob("*.csv"))],
                    ignore_index=True)
    if args.models:
        raw = raw[raw["model"].isin(args.models)]
    # Les comparaisons appariées supposent des splits identiques entre dossiers.
    sizes = raw.groupby(["dataset", "fold"])[["n_train", "n_test"]].nunique()
    assert (sizes == 1).all().all(), "splits différents entre dossiers de résultats (seed / max_samples ?)"
    info = pd.read_csv(dirs[0] / "datasets.csv")
    run_infos = [json.loads((d / "run_info.json").read_text()) for d in dirs]
    df = clean(raw)
    dropped = sorted(set(raw["dataset"]) - set(df["dataset"]))
    n_err = int((raw["error"].fillna("") != "").sum())
    metric = args.metric

    # --- Tableaux
    m = mean_matrix(df, metric)
    s = df.groupby(["dataset", "model"])[metric].std().unstack()
    order = list(average_ranks(df, metric).index)
    per_ds = m[order].round(3).astype(str) + " ± " + s[order].round(3).astype(str)
    per_ds = per_ds.loc[info.set_index("dataset").loc[m.index, "n_used"].sort_values().index]

    ranks = average_ranks(df, metric)
    agg = pd.DataFrame({
        "rang moyen": ranks,
        f"{metric} moyen": m.mean()[ranks.index],
        "log_loss moyen": mean_matrix(df, "log_loss").mean()[ranks.index],
        "temps médian fit+predict (s)": (df["fit_time"] + df["predict_time"]).groupby(df["model"]).median()[ranks.index],
    })
    fr = friedman(df, metric)
    cd = nemenyi_cd(fr["n_models"], fr["n_datasets"])
    pw = pairwise_vs_reference(df, args.reference, metric)

    # --- Figures
    plots.cd_diagram(df, str(fig_dir / "cd_diagram.png"), metric)
    delta = plots.delta_vs_gbdt(df, info, str(fig_dir / "delta_vs_gbdt.png"), args.reference, metric)
    plots.time_vs_rank(df, str(fig_dir / "time_vs_rank.png"), metric)

    # --- Effet du tuning (si des modèles *-tuned sont présents avec leur version par défaut)
    tuning_lines = []
    for tuned in [c for c in m.columns if c.endswith("-tuned")]:
        base = tuned.removesuffix("-tuned")
        if base not in m.columns:
            continue
        pt = pairwise_vs_reference(df[df["model"].isin([tuned, base])], tuned, metric)
        t_tuned = df.loc[df["model"] == tuned, "fit_time"].median()
        t_base = df.loc[df["model"] == base, "fit_time"].median()
        tuning_lines.append(pt.assign(**{"fit médian défaut (s)": t_base, "fit médian réglé (s)": t_tuned}))
    tuning_md = []
    if tuning_lines:
        tuning_md = ["## Effet du tuning Optuna (réglé vs défaut, Wilcoxon apparié sur les datasets)", "",
                     fmt_table(fmt_p(pd.concat(tuning_lines).set_index("reference").drop(columns="p_holm")), ".4f"),
                     ""]

    # --- Résumé
    run_lines = []
    for d, ri in zip(dirs, run_infos):
        cfg = ri["config"]
        extra = (f", Optuna {cfg['n_trials']} essais, CV interne {cfg['inner_splits']} folds"
                 if any(mm.endswith("-tuned") for mm in cfg["models_evaluated"]) else "")
        run_lines.append(f"- `{d}` : {', '.join(cfg['models_evaluated'])} — {cfg['n_splits']}-fold x "
                         f"{cfg['n_repeats']} répétitions, max {cfg['max_samples']} lignes, graine {cfg['seed']}"
                         f"{extra} ; ignorés : {cfg['models_skipped'] or 'aucun'}")
    env = run_infos[0]["environment"]
    lines = [
        "# Résultats",
        "",
        *run_lines,
        f"- Modèles analysés : {', '.join(sorted(df['model'].unique()))}",
        f"- Datasets analysés : {fr['n_datasets']} (exclus faute de résultats complets : {dropped or 'aucun'}) ; "
        f"runs en erreur : {n_err}",
        f"- Matériel : {env['platform']}, {env['cpu_count']} cœurs, torch device = {env['torch_device']}",
        "",
        "## Classement global",
        "",
        fmt_table(agg),
        "",
        f"Test de Friedman : χ² = {fr['statistic']:.2f}, p = {fr['p_value']:.2g}. "
        f"Différence critique de Nemenyi (α = 0.05) : CD = {cd:.2f} rang.",
        "",
        f"## {args.reference} vs chaque modèle (Wilcoxon apparié sur les datasets, correction de Holm)",
        "",
        fmt_table(fmt_p(pw.set_index("vs").drop(columns="reference")), ".4f"),
        "",
        *tuning_md,
        f"## {args.reference} vs meilleur GBDT, par dataset (t-test corrigé de Nadeau–Bengio)",
        "",
        fmt_table(fmt_p(delta.set_index("dataset")), ".4f"),
        "",
        f"## {metric} par dataset (moyenne ± écart-type sur les folds, trié par taille)",
        "",
        fmt_table(per_ds),
        "",
        "## Datasets",
        "",
        fmt_table(info, index=False),
        "",
    ]
    (res / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:30]))
    print(f"\n[+] Résumé : {res / 'summary.md'} — figures : {fig_dir}/")


if __name__ == "__main__":
    main()
