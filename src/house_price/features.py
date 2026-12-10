"""Feature engineering and preprocessing.

Every step that learns something from the data (medians, modes, skewness,
category levels, scaling) lives inside a scikit-learn transformer, so it is
fitted on the training fold only. This prevents test or validation data from
leaking into preprocessing, which the original notebook did by imputing and
encoding the merged train + test table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# In this dataset "NA" usually means the feature is absent (no pool, no garage...),
# not that the value is unknown. See data/raw/data_description.txt.
ABSENT_CATEGORICAL = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]
ABSENT_NUMERIC = [
    "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea",
]

QUALITY_SCALE = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINAL_MAPS = {
    **{col: QUALITY_SCALE for col in [
        "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual",
        "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
    ]},
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "CentralAir": {"N": 0, "Y": 1},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
}
# Numeric codes that are really categories.
NUMERIC_AS_CATEGORY = ["MSSubClass", "MoSold"]
# Near-constant or identifier columns that carry no signal.
DROP_COLUMNS = ["Id", "Utilities", "Street", "PoolQC"]


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean the raw Kaggle columns and add domain features.

    Learned state: the median LotFrontage of each neighbourhood, fitted on the
    training data only.
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.lot_frontage_by_nbhd_ = X.groupby("Neighborhood")["LotFrontage"].median().to_dict()
        self.lot_frontage_global_ = float(X["LotFrontage"].median())
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()

        for col in ABSENT_CATEGORICAL:
            if col in X:
                X[col] = X[col].astype(object).where(X[col].notna(), "None")
        for col in ABSENT_NUMERIC:
            if col in X:
                X[col] = X[col].fillna(0)

        nbhd_median = X["Neighborhood"].map(self.lot_frontage_by_nbhd_)
        X["LotFrontage"] = X["LotFrontage"].fillna(nbhd_median).fillna(self.lot_frontage_global_)
        X["GarageYrBlt"] = X["GarageYrBlt"].fillna(X["YearBuilt"])

        # Domain features
        X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        X["TotalBath"] = (X["FullBath"] + 0.5 * X["HalfBath"]
                          + X["BsmtFullBath"] + 0.5 * X["BsmtHalfBath"])
        X["TotalPorchSF"] = (X["OpenPorchSF"] + X["EnclosedPorch"] + X["3SsnPorch"]
                             + X["ScreenPorch"] + X["WoodDeckSF"])
        X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
        X["RemodAge"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)
        X["GarageAge"] = (X["YrSold"] - X["GarageYrBlt"]).clip(lower=0)
        X["IsRemodeled"] = (X["YearRemodAdd"] != X["YearBuilt"]).astype(int)
        X["HasGarage"] = (X["GarageArea"] > 0).astype(int)
        X["HasBsmt"] = (X["TotalBsmtSF"] > 0).astype(int)
        X["Has2ndFlr"] = (X["2ndFlrSF"] > 0).astype(int)
        X["HasFireplace"] = (X["Fireplaces"] > 0).astype(int)
        X["HasPool"] = (X["PoolArea"] > 0).astype(int)
        X["QualLivArea"] = X["OverallQual"] * X["GrLivArea"]

        for col, mapping in ORDINAL_MAPS.items():
            if col in X:
                X[col] = X[col].map(mapping).astype(float)

        for col in NUMERIC_AS_CATEGORY:
            X[col] = X[col].astype("Int64").astype(str).astype(object)

        X = X.drop(columns=[c for c in DROP_COLUMNS if c in X])
        # Make string columns plain object dtype so column selectors are stable
        # across pandas versions.
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].astype(object)
        return X


class SkewedLog1p(BaseEstimator, TransformerMixin):
    """Apply log1p to non-negative numeric columns whose training skew exceeds a threshold."""

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        skew = pd.DataFrame(X).skew().to_numpy()
        non_negative = np.nanmin(X, axis=0) >= 0
        self.mask_ = (np.abs(skew) > self.threshold) & non_negative
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        X[:, self.mask_] = np.log1p(np.clip(X[:, self.mask_], 0, None))
        return X


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log_skewed", SkewedLog1p()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=False)),
    ])
    encode = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("engineer", HouseFeatureEngineer()), ("encode", encode)])
