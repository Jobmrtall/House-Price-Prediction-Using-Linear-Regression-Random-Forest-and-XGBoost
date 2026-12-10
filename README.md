# Ames House Price Prediction

**Predicting residential sale prices from 79 property characteristics with regularised regression and gradient
boosting, presented through an interactive analytics dashboard.**

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://eyob-house-price-predictor.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-f7931e?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-boosting-2c7fb8)
![License](https://img.shields.io/badge/license-AGPL--3.0-informational)

**Live dashboard:** [eyob-house-price-predictor.streamlit.app](https://eyob-house-price-predictor.streamlit.app)

---

## Overview

Property valuation is a classic tabular prediction problem. The data mixes physical attributes, quality
ratings, location and sale conditions, and many values are missing for meaningful reasons: a house with no garage
has no garage quality. This project builds a reproducible, leakage-free pipeline that turns these raw records into
accurate price estimates, compares eight modelling approaches under one evaluation protocol, and serves the
selected model through a dashboard for market exploration and what-if valuation.

**Data:** 1,460 residential sales in Ames, Iowa (2006–2010), from the
[Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques),
originally compiled by De Cock (2011).

## Highlights

- **About 7% average error on unseen houses.** Holdout R² is 0.937 and the mean absolute error is $12.9k.
- **Leakage-free by design.** Every learned transformation is fitted inside cross-validation folds.
- **Eight models compared** under identical folds, with selection made before the holdout was examined.
- **Interpretable.** Permutation importance, error analysis by neighbourhood, and what-if sensitivity curves.
- **Deployed** as a five-page interactive dashboard.

## Approach

```
raw records ─► domain cleaning ─► feature engineering ─► encoding & scaling ─► model ─► log-price ─► $ price
               (fit on training folds only, inside one scikit-learn Pipeline)
```

| Stage | What was done and why |
|---|---|
| **Missing data** | Where "NA" means the feature is absent (no pool, basement or garage), it becomes its own category or a zero instead of being imputed. Lot frontage is filled with the median of the house's neighbourhood. |
| **Feature engineering** | Total floor area, total bathrooms, total porch area, house, remodel and garage age, presence flags, and an overall-quality × living-area interaction. |
| **Encoding** | Quality scales (Poor → Excellent) become ordinal numbers. Nominal variables are one-hot encoded, with rare levels grouped. Skewed areas are log-transformed. |
| **Target** | Sale price is modelled on the log scale. This matches the competition metric and stabilises variance. |
| **Outliers** | Two partial sales flagged by the dataset's author (over 4,000 sq ft and under $300k) are excluded from training only. |
| **Validation** | A stratified 20% holdout is set aside first. Every model is tuned with 5-fold randomized search on the remaining 80%, and the final model is selected on cross-validation alone. |
| **Models** | Linear regression, Ridge, Lasso, ElasticNet, Random Forest, XGBoost, LightGBM, and an equal-weight blend of ElasticNet, XGBoost and LightGBM. |

## Results

Performance on the 20% holdout set (292 houses not used for training, tuning or selection):

| Model | CV RMSLE (mean ± SD) | Holdout RMSLE | Holdout MAE | Holdout MAPE | Holdout R² |
|---|---|---|---|---|---|
| **Blend (ElasticNet + XGBoost + LightGBM)** | **0.111 ± 0.012** | 0.101 | **$12,940** | **7.3%** | **0.937** |
| Lasso | 0.114 ± 0.012 | 0.100 | $13,940 | 7.5% | 0.929 |
| ElasticNet | 0.114 ± 0.012 | 0.100 | $13,953 | 7.5% | 0.929 |
| Ridge | 0.116 ± 0.012 | 0.101 | $14,054 | 7.6% | 0.928 |
| XGBoost | 0.116 ± 0.010 | 0.108 | $13,526 | 7.8% | 0.932 |
| LightGBM | 0.117 ± 0.011 | 0.110 | $13,375 | 7.8% | 0.934 |
| Linear Regression | 0.122 ± 0.012 | 0.115 | $15,037 | 8.5% | 0.920 |
| Random Forest | 0.131 ± 0.013 | 0.125 | $15,004 | 8.7% | 0.906 |

*RMSLE is the root mean squared error of log prices (the Kaggle metric). MAE is the mean absolute error, and MAPE
the mean absolute percentage error.*

**Key findings**

- With careful feature engineering, **regularised linear models are as accurate as gradient boosting** on this
  dataset. Blending the two families gives the lowest dollar error, because their mistakes only partly overlap.
- The differences between the top four models are within cross-validation noise. The blend was chosen before the
  holdout was examined, so its holdout score is an unbiased estimate.
- **Living area and overall quality dominate.** After them come basement area, first-floor area, year built and
  overall condition (permutation importance on the holdout).
- Dimensionality reduction (PCA), tried in an earlier version, lowered accuracy and was dropped.

## Interactive dashboard

| Page | Purpose |
|---|---|
| **Market overview** | Filterable KPIs, price distribution, price vs. living area by quality, median price by neighbourhood, and trends by construction decade. |
| **Price estimator** | Valuation of a described property with an empirical 80% range. Unset details are filled from similar sales. It also shows what-if curves for quality and size, and the most comparable past sales. |
| **Model performance** | Model comparison, predicted vs. actual, error distribution, feature importance, and error by neighbourhood. |
| **Batch predictions** | Scoring of an uploaded CSV, with downloadable results. |
| **About** | Methodology and limitations. |

## Project evolution

An earlier version of this analysis lives in
[`notebooks/01_exploratory_analysis_original.ipynb`](notebooks/01_exploratory_analysis_original.ipynb). The current
version changes it in these ways:

- It fixes data leakage. The original imputed and encoded the training and test sets together.
- It replaces generic imputation with domain-aware handling of missing values.
- It corrects a metric-reporting error, where MSE was labelled as RMSE.
- It adds a held-out evaluation protocol.
- It restructures the notebook into a tested Python package.

## Tech stack

Python · pandas · scikit-learn · XGBoost · LightGBM · SciPy · Plotly · Streamlit · pytest

## Repository structure

```
├── streamlit_app.py            # Interactive dashboard
├── src/house_price/
│   ├── features.py             # Domain cleaning, feature engineering, preprocessing pipeline
│   ├── models.py               # Candidate models and hyperparameter search spaces
│   ├── train.py                # Training, model comparison, selection and artefact export
│   └── predict.py              # Model loading and inference
├── models/                     # Trained model, metrics, comparison table, feature importance
├── data/raw/                   # Kaggle data and data dictionary
├── reports/                    # Kaggle test-set predictions
├── notebooks/                  # Original exploratory analysis
└── tests/                      # Unit tests
```

## Reproducibility

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m house_price.train   # retrains and regenerates every file in models/
pytest -q
```

## Limitations and future work

- **Time and place.** The sales are from 2006–2010 in one Midwestern US city, so the model does not reflect
  current prices or other markets.
- **Uncertainty.** The 80% range is based on holdout residuals and has a constant relative width. Conformal or
  quantile regression would give intervals specific to each house.
- **Interpretation.** Permutation importance shows what the model relies on, not what causes prices. SHAP
  explanations for individual houses are a natural next step.

## Author

**Eyob Mulugeta**, Registered Nurse and MSc candidate in Public Health Data Science, Addis Ababa University ·
[GitHub](https://github.com/Jobmrtall)

## License

[GNU AGPL-3.0](LICENSE)

## Reference

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.
*Journal of Statistics Education*, 19(3).
