"""Partie 2 — GBDT réglés par Optuna, en validation croisée *imbriquée*.

``TunedGBDT`` est un estimateur scikit-learn : son ``fit`` lance la recherche
d'hyperparamètres **uniquement sur les données qu'on lui donne**, c'est-à-dire le
fold d'entraînement externe. Le fold de test externe n'intervient jamais dans le
choix des hyperparamètres : c'est ce qui rend l'estimation non biaisée.

Pour chaque fold externe :
1. CV interne stratifiée (``inner_splits`` folds) sur le train externe ;
2. Optuna (sampler TPE, graine fixée) propose ``n_trials`` configurations, chacune
   notée par sa ROC-AUC moyenne en CV interne. Le nombre d'arbres est choisi par
   *early stopping* (sur la log-loss) dans chaque fold interne ;
3. le premier essai est **la configuration par défaut de la librairie** : le tuning
   part donc du défaut et ne peut, en CV interne, que l'égaler ou l'améliorer ;
4. le modèle final est ré-entraîné sur tout le train externe avec la meilleure
   configuration et ``n_estimators`` = moyenne des meilleures itérations internes.

Les espaces de recherche sont classiques. Ils s'inspirent de ceux de Grinsztajn
et al. (2022) et de TabArena, en plus resserrés vu le petit budget.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold


def _xgb_space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-1, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
    }


def _lgbm_space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 256, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
    }


# Valeurs par défaut des librairies, enfilées comme premier essai.
# (0 est hors d'une échelle log : on le remplace par la borne basse 1e-8 ≈ 0.)
_DEFAULTS = {
    "xgboost": {"learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0, "subsample": 1.0,
                "colsample_bytree": 1.0, "reg_alpha": 1e-8, "reg_lambda": 1.0},
    "lightgbm": {"learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20, "subsample": 1.0,
                 "colsample_bytree": 1.0, "reg_alpha": 1e-8, "reg_lambda": 1e-8},
}
_SPACES = {"xgboost": _xgb_space, "lightgbm": _lgbm_space}


class TunedGBDT(ClassifierMixin, BaseEstimator):
    def __init__(self, library: str = "xgboost", n_trials: int = 30, inner_splits: int = 3,
                 early_stopping_rounds: int = 50, max_estimators: int = 2000,
                 random_state: int = 0, n_jobs: int = 1):
        self.library = library
        self.n_trials = n_trials
        self.inner_splits = inner_splits
        self.early_stopping_rounds = early_stopping_rounds
        self.max_estimators = max_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    # --- construction / entraînement d'un modèle de la librairie choisie
    def _make(self, params: dict, n_estimators: int, early_stopping: bool):
        common = {"n_estimators": n_estimators, "random_state": self.random_state, "n_jobs": self.n_jobs}
        if self.library == "xgboost":
            from xgboost import XGBClassifier

            es = {"early_stopping_rounds": self.early_stopping_rounds} if early_stopping else {}
            return XGBClassifier(**params, **common, **es, verbosity=0)
        from lightgbm import LGBMClassifier

        # subsample n'est actif dans LightGBM que si subsample_freq > 0
        return LGBMClassifier(**params, **common, subsample_freq=1, verbose=-1)

    def _fit_es(self, params, X_tr, y_tr, X_va, y_va):
        """Entraîne avec early stopping, retourne (modèle, nb d'arbres retenu)."""
        m = self._make(params, self.max_estimators, early_stopping=True)
        if self.library == "xgboost":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            return m, int(m.best_iteration) + 1
        import lightgbm as lgb

        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
        return m, int(m.best_iteration_ or self.max_estimators)

    def fit(self, X, y):
        import optuna

        from .evaluation import compute_metrics

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        splits = list(StratifiedKFold(self.inner_splits, shuffle=True,
                                      random_state=self.random_state).split(X, y))

        def objective(trial):
            params = _SPACES[self.library](trial)
            scores, iters = [], []
            for tr, va in splits:
                m, n_it = self._fit_es(params, X[tr], y[tr], X[va], y[va])
                scores.append(compute_metrics(y[va], m.predict_proba(X[va]), n_classes)["roc_auc"])
                iters.append(n_it)
            trial.set_user_attr("n_estimators", int(round(np.mean(iters))))
            return float(np.mean(scores))

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.enqueue_trial(_DEFAULTS[self.library])
        study.optimize(objective, n_trials=self.n_trials)

        best = study.best_trial
        self.best_params_ = dict(best.params)
        self.best_n_estimators_ = best.user_attrs["n_estimators"]
        self.inner_score_ = best.value
        self.default_inner_score_ = study.trials[0].value
        self.model_ = self._make(self.best_params_, self.best_n_estimators_, early_stopping=False)
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
