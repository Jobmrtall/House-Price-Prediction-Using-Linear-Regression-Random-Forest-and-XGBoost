"""Train, compare and save house price models.

Usage:
    python -m house_price.train            # full run with hyperparameter search
    python -m house_price.train --quick    # fewer search iterations (for testing)

Protocol
--------
1. Hold out 20% of the labelled Kaggle training data, stratified by price decile.
   The holdout is touched only once, for the final comparison.
2. On the remaining 80%: drop the two documented partial-sale outliers
   (GrLivArea > 4000 sq ft and SalePrice < $300k), then tune each model with
   5-fold randomized search on log1p(SalePrice).
3. Pick the model with the best cross-validated RMSLE. Report every model on
   the holdout set.
4. Refit the chosen configuration on all labelled data and save it for the app.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split

from . import config as C
from .models import blend, candidates, rmsle_from_log


def load_train() -> pd.DataFrame:
    return pd.read_csv(C.TRAIN_CSV)


def drop_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the partial sales flagged by the dataset author (De Cock, 2011)."""
    mask = (df["GrLivArea"] > 4000) & (df[C.TARGET] < 300_000)
    return df.loc[~mask]


def price_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "rmsle": rmsle_from_log(np.log1p(y_true), np.log1p(y_pred)),
        "rmse_usd": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae_usd": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def wrap(estimator):
    return TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)


def input_schema(df: pd.DataFrame) -> dict:
    """Defaults and ranges for every raw input column, used by the app's form."""
    schema = {}
    for col in df.columns.drop([C.ID_COL, C.TARGET]):
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            schema[col] = {
                "type": "numeric",
                "default": float(s.median()) if s.notna().any() else 0.0,
                "min": float(s.min()), "max": float(s.max()),
            }
        else:
            counts = s.fillna("NA").value_counts()
            schema[col] = {"type": "categorical", "default": counts.index[0],
                           "options": counts.index.tolist()}
    return schema


def main(quick: bool = False) -> None:
    t0 = time.time()
    df = load_train()
    X_all, y_all = df.drop(columns=[C.TARGET]), df[C.TARGET]

    price_bins = pd.qcut(y_all, 10, labels=False)
    X_tr, X_ho, y_tr, y_ho = train_test_split(
        X_all, y_all, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=price_bins)

    train_df = drop_outliers(pd.concat([X_tr, y_tr], axis=1))
    X_tr, y_tr = train_df.drop(columns=[C.TARGET]), train_df[C.TARGET]
    y_tr_log = np.log1p(y_tr)
    print(f"train {len(X_tr)} rows (after outlier removal) | holdout {len(X_ho)} rows")

    cv = KFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    scoring = "neg_root_mean_squared_error"
    tuned, rows = {}, []

    for name, (pipe, space, n_iter) in candidates().items():
        t = time.time()
        if space is None:
            scores = -cross_val_score(pipe, X_tr, y_tr_log, cv=cv, scoring=scoring)
            best = clone(pipe).fit(X_tr, y_tr_log)
            params = {}
        else:
            search = RandomizedSearchCV(
                pipe, space, n_iter=max(3, n_iter // 5) if quick else n_iter, cv=cv,
                scoring=scoring, random_state=C.RANDOM_STATE, n_jobs=1, refit=True)
            search.fit(X_tr, y_tr_log)
            i = search.best_index_
            scores = np.array([-search.cv_results_[f"split{k}_test_score"][i]
                               for k in range(C.CV_FOLDS)])
            best, params = search.best_estimator_, search.best_params_
        tuned[name] = best
        ho_pred = np.expm1(best.predict(X_ho))
        rows.append({"model": name, "cv_rmsle_mean": scores.mean(), "cv_rmsle_std": scores.std(),
                     **{f"holdout_{k}": v for k, v in price_metrics(y_ho, ho_pred).items()},
                     "best_params": json.dumps({k.replace("model__", ""): (round(v, 5) if isinstance(v, float) else v)
                                                for k, v in params.items()})})
        print(f"{name:18s} CV RMSLE {scores.mean():.4f} ± {scores.std():.4f} | "
              f"holdout RMSLE {rows[-1]['holdout_rmsle']:.4f} | {time.time() - t:.0f}s")

    # Blend of the tuned linear and boosted models
    t = time.time()
    ens = blend({k: clone(v) for k, v in tuned.items()})
    scores = -cross_val_score(ens, X_tr, y_tr_log, cv=cv, scoring=scoring)
    ens.fit(X_tr, y_tr_log)
    tuned["Blend (ElasticNet + XGBoost + LightGBM)"] = ens
    ho_pred = np.expm1(ens.predict(X_ho))
    rows.append({"model": "Blend (ElasticNet + XGBoost + LightGBM)", "cv_rmsle_mean": scores.mean(),
                 "cv_rmsle_std": scores.std(),
                 **{f"holdout_{k}": v for k, v in price_metrics(y_ho, ho_pred).items()},
                 "best_params": json.dumps({"weights": "equal"})})
    print(f"{'Blend':18s} CV RMSLE {scores.mean():.4f} ± {scores.std():.4f} | "
          f"holdout RMSLE {rows[-1]['holdout_rmsle']:.4f} | {time.time() - t:.0f}s")

    comparison = pd.DataFrame(rows).sort_values("cv_rmsle_mean").reset_index(drop=True)
    best_name = comparison.loc[0, "model"]
    best_log_model = tuned[best_name]
    print(f"\nSelected by CV: {best_name}")

    # Holdout diagnostics for the selected model
    ho_pred = np.expm1(best_log_model.predict(X_ho))
    holdout = pd.DataFrame({C.ID_COL: X_ho[C.ID_COL].values, "Neighborhood": X_ho["Neighborhood"].values,
                            "OverallQual": X_ho["OverallQual"].values, "GrLivArea": X_ho["GrLivArea"].values,
                            "actual": y_ho.values, "predicted": ho_pred})
    log_resid = np.log1p(holdout["actual"]) - np.log1p(holdout["predicted"])
    interval = {"p10": float(np.quantile(log_resid, 0.10)), "p90": float(np.quantile(log_resid, 0.90))}

    print("Computing permutation importance on the holdout set...")
    rmsle_scorer = make_scorer(lambda a, b: rmsle_from_log(np.log1p(a), np.log1p(b)), greater_is_better=False)
    wrapped_eval = wrap(clone(best_log_model)).fit(X_tr, y_tr)
    pi = permutation_importance(wrapped_eval, X_ho, y_ho, scoring=rmsle_scorer,
                                n_repeats=3 if quick else 5, random_state=C.RANDOM_STATE)
    importance = (pd.DataFrame({"feature": X_ho.columns, "importance_mean": pi.importances_mean,
                                "importance_std": pi.importances_std})
                  .query("feature != @C.ID_COL")
                  .sort_values("importance_mean", ascending=False).reset_index(drop=True))

    # Final model: same configuration, refit on all labelled data (outliers removed)
    full = drop_outliers(df)
    final_model = wrap(clone(best_log_model)).fit(full.drop(columns=[C.TARGET]), full[C.TARGET])

    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, C.MODEL_PATH, compress=3)
    comparison.to_csv(C.COMPARISON_PATH, index=False)
    holdout.to_csv(C.HOLDOUT_PATH, index=False)
    importance.to_csv(C.IMPORTANCE_PATH, index=False)
    with open(C.MODELS_DIR / "input_schema.json", "w") as f:
        json.dump(input_schema(df), f, indent=1)

    best_row = comparison.loc[0]
    metrics = {
        "selected_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train_rows": int(len(X_tr)), "n_holdout_rows": int(len(X_ho)),
        "n_final_training_rows": int(len(full)),
        "cv_rmsle_mean": float(best_row["cv_rmsle_mean"]), "cv_rmsle_std": float(best_row["cv_rmsle_std"]),
        "holdout": {k.replace("holdout_", ""): float(best_row[k]) for k in best_row.index if k.startswith("holdout_")},
        "log_residual_interval_80": interval,
        "quick_run": quick,
    }
    with open(C.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    test = pd.read_csv(C.TEST_CSV)
    pd.DataFrame({C.ID_COL: test[C.ID_COL], C.TARGET: final_model.predict(test)}).to_csv(
        C.SUBMISSION_PATH, index=False)

    print(comparison[["model", "cv_rmsle_mean", "holdout_rmsle", "holdout_mae_usd", "holdout_r2"]]
          .to_string(index=False))
    print(f"\nSaved model to {C.MODEL_PATH.relative_to(C.ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fewer search iterations")
    main(**vars(parser.parse_args()))
