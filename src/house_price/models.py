"""Candidate models and their hyperparameter search spaces.

All candidates predict log1p(SalePrice). The final model wraps the winner in a
TransformedTargetRegressor so callers work with prices in dollars.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import RANDOM_STATE
from .features import build_preprocessor


def _pipe(model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def candidates() -> dict[str, tuple[Pipeline, dict | None, int]]:
    """Return {name: (pipeline, param_distributions or None, n_iter)}."""
    return {
        "Linear Regression": (_pipe(LinearRegression()), None, 0),
        "Ridge": (_pipe(Ridge()), {"model__alpha": loguniform(1e-1, 1e3)}, 25),
        "Lasso": (_pipe(Lasso(max_iter=50_000)), {"model__alpha": loguniform(1e-5, 1e-1)}, 25),
        "ElasticNet": (
            _pipe(ElasticNet(max_iter=50_000)),
            {"model__alpha": loguniform(1e-5, 1e-1), "model__l1_ratio": uniform(0.05, 0.9)},
            30,
        ),
        "Random Forest": (
            _pipe(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
            {
                "model__n_estimators": randint(200, 500),
                "model__max_features": uniform(0.1, 0.4),
                "model__min_samples_leaf": randint(1, 5),
                "model__max_depth": [None, 15, 25],
            },
            10,
        ),
        "XGBoost": (
            _pipe(XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist")),
            {
                "model__n_estimators": randint(400, 1500),
                "model__learning_rate": loguniform(0.01, 0.1),
                "model__max_depth": randint(2, 6),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.3, 0.6),
                "model__min_child_weight": randint(1, 6),
                "model__reg_lambda": loguniform(1e-2, 10),
            },
            25,
        ),
        "LightGBM": (
            _pipe(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
            {
                "model__n_estimators": randint(400, 1500),
                "model__learning_rate": loguniform(0.01, 0.1),
                "model__num_leaves": randint(4, 32),
                "model__min_child_samples": randint(5, 30),
                "model__subsample": uniform(0.6, 0.4),
                "model__subsample_freq": [1],
                "model__colsample_bytree": uniform(0.3, 0.6),
                "model__reg_lambda": loguniform(1e-2, 10),
            },
            25,
        ),
    }


def blend(fitted_by_name: dict, members=("ElasticNet", "XGBoost", "LightGBM")) -> VotingRegressor:
    """Equal-weight average of tuned linear and boosted models (unfitted clone params)."""
    return VotingRegressor([(name.replace(" ", "_"), fitted_by_name[name]) for name in members])


def rmsle_from_log(y_log_true, y_log_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_log_true) - np.asarray(y_log_pred)) ** 2)))
