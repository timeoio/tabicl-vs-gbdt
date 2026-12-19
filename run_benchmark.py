"""Lance le benchmark et écrit les résultats bruts (un CSV par dataset).

Exemples :
    python run_benchmark.py                          # suite complète, tous les modèles
    python run_benchmark.py --datasets diabetes credit-g --models TabICL XGBoost
    python run_benchmark.py --n-splits 5 --n-repeats 3 --max-samples 3000

Les résultats déjà calculés (results/raw/<dataset>.csv) sont réutilisés, sauf --force.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from tabbench.datasets import SUITE, load_dataset
from tabbench.evaluation import evaluate_dataset
from tabbench.models import ALL_MODELS, TUNED_MODELS, check_available

PACKAGES = ["tabicl", "tabpfn", "xgboost", "lightgbm", "scikit-learn", "torch", "numpy", "pandas", "scipy"]


def environment_info() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        threads = torch.get_num_threads()
    except ImportError:
        device, threads = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_device": device,
        "torch_threads": threads,
        "packages": versions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(SUITE), choices=list(SUITE))
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS + TUNED_MODELS)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1, help="threads par modèle")
    ap.add_argument("--fold-jobs", type=int, default=1, help="folds externes en parallèle")
    ap.add_argument("--n-trials", type=int, default=30, help="essais Optuna (modèles *-tuned)")
    ap.add_argument("--inner-splits", type=int, default=3, help="folds de la CV interne (modèles *-tuned)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true", help="recalcule même si le CSV existe")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    # Vérification + warm-up de chaque modèle (le chargement du checkpoint n'est
    # ainsi pas compté dans les temps du premier dataset).
    models, skipped = [], {}
    for m in args.models:
        err = check_available(m)
        if err is None:
            models.append(m)
        else:
            skipped[m] = err
            print(f"[!] {m} indisponible, ignoré : {err}")
    print(f"[+] Modèles évalués : {models}")

    run_info = {
        "config": vars(args) | {"models_evaluated": models, "models_skipped": skipped},
        "environment": environment_info(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    infos = []
    for name in args.datasets:
        ds = load_dataset(name, max_samples=args.max_samples, seed=args.seed)
        infos.append(ds.describe())
        path = out / "raw" / f"{name}.csv"
        if path.exists() and not args.force:
            print(f"[=] {name} : déjà calculé ({path}), ignoré")
            continue
        print(f"[*] {name} : {ds.X.shape[0]} x {ds.X.shape[1]}, {ds.n_classes} classes")
        t0 = time.perf_counter()
        res = evaluate_dataset(ds, models, args.n_splits, args.n_repeats, args.seed, args.n_jobs,
                               fold_jobs=args.fold_jobs, log=lambda s: print(s, flush=True),
                               n_trials=args.n_trials, inner_splits=args.inner_splits)
        res.to_csv(path, index=False)
        print(f"[+] {name} terminé en {time.perf_counter() - t0:.0f}s")

    pd.DataFrame(infos).to_csv(out / "datasets.csv", index=False)
    run_info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False))
    print("[+] Terminé. Lancer ensuite make_report.py (voir le README).")


if __name__ == "__main__":
    main()
