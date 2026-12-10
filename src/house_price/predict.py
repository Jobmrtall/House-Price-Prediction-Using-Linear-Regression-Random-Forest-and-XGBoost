"""Load the trained model and make predictions.

Usage:
    python -m house_price.predict data/raw/test.csv predictions.csv
"""

from __future__ import annotations

import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from . import config as C
from .models import blend, candidates
from .train import drop_outliers


def load_schema() -> dict:
    with open(C.MODELS_DIR / "input_schema.json") as f:
        return json.load(f)


def load_metrics() -> dict:
    with open(C.METRICS_PATH) as f:
        return json.load(f)


def rebuild_model():
    """Refit the selected configuration from saved hyperparameters.

    Used when the saved joblib file cannot be loaded, for example because the
    deployment server has a different scikit-learn version.
    """
    comparison = pd.read_csv(C.COMPARISON_PATH).set_index("model")
    selected = load_metrics()["selected_model"]
    specs = candidates()

    def configured(name):
        pipe = specs[name][0]
        params = json.loads(comparison.loc[name, "best_params"])
        return pipe.set_params(**{f"model__{k}": v for k, v in params.items()})

    if selected.startswith("Blend"):
        estimator = blend({n: configured(n) for n in ("ElasticNet", "XGBoost", "LightGBM")})
    else:
        estimator = configured(selected)
    df = drop_outliers(pd.read_csv(C.TRAIN_CSV))
    model = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return model.fit(df.drop(columns=[C.TARGET]), df[C.TARGET])


def load_model():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # treat version-mismatch warnings as failures
            return joblib.load(C.MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not load saved model ({exc!r}); refitting from saved parameters.")
        return rebuild_model()


def make_input_row(overrides: dict, schema: dict | None = None) -> pd.DataFrame:
    """One raw input row: typical values for every column, replaced by `overrides`."""
    schema = schema or load_schema()
    row = {C.ID_COL: 0}
    for col, spec in schema.items():
        value = overrides.get(col, spec["default"])
        row[col] = np.nan if value == "NA" else value
    return pd.DataFrame([row])


def predict_frame(model, df: pd.DataFrame) -> np.ndarray:
    df = df.drop(columns=[C.TARGET], errors="ignore").copy()
    if C.ID_COL not in df:
        df.insert(0, C.ID_COL, range(1, len(df) + 1))
    return model.predict(df)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = pd.read_csv(sys.argv[1])
    preds = predict_frame(load_model(), data)
    out = pd.DataFrame({C.ID_COL: data.get(C.ID_COL, range(1, len(data) + 1)), C.TARGET: preds})
    out.to_csv(sys.argv[2], index=False)
    print(f"Wrote {len(out)} predictions to {sys.argv[2]}")
