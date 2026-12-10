import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from house_price import config as C  # noqa: E402
from house_price.features import HouseFeatureEngineer, build_preprocessor  # noqa: E402
from house_price.predict import load_model, load_schema, make_input_row, predict_frame  # noqa: E402
from house_price.train import drop_outliers  # noqa: E402


@pytest.fixture(scope="module")
def train():
    return pd.read_csv(C.TRAIN_CSV)


def test_engineer_fills_absent_features(train):
    out = HouseFeatureEngineer().fit(train).transform(train)
    assert out["LotFrontage"].isna().sum() == 0
    assert (out.loc[train["GarageType"].isna(), "GarageQual"] == 0).all()
    assert {"TotalSF", "TotalBath", "HouseAge", "QualLivArea"} <= set(out.columns)
    assert "Id" not in out.columns


def test_engineer_learns_from_training_rows_only(train):
    a, b = train.iloc[:700], train.iloc[700:].copy()
    b["LotFrontage"] = np.nan
    eng = HouseFeatureEngineer().fit(a)
    filled = eng.transform(b)["LotFrontage"]
    expected = b["Neighborhood"].map(a.groupby("Neighborhood")["LotFrontage"].median()).fillna(a["LotFrontage"].median())
    assert np.allclose(filled, expected)


def test_preprocessor_handles_unseen_categories(train):
    X, y = train.drop(columns=[C.TARGET]), np.log1p(train[C.TARGET])
    pipe = Pipeline([("pre", build_preprocessor()), ("m", Ridge(alpha=10))]).fit(X, y)
    new = X.head(3).copy()
    new["Neighborhood"] = "Atlantis"
    new["MSZoning"] = np.nan
    assert np.isfinite(pipe.predict(new)).all()


def test_outliers_removed(train):
    assert len(train) - len(drop_outliers(train)) == 2


@pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="train the model first")
def test_saved_model_predicts_sensible_prices():
    model, schema = load_model(), load_schema()
    small = predict_frame(model, make_input_row({"OverallQual": 4, "GrLivArea": 900, "1stFlrSF": 900}, schema))[0]
    large = predict_frame(model, make_input_row({"OverallQual": 9, "GrLivArea": 2600, "1stFlrSF": 1500,
                                                 "2ndFlrSF": 1100}, schema))[0]
    assert 40_000 < small < large < 800_000
