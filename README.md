# House Price Prediction: Regularised Regression and Gradient Boosting

Predicts sale prices of homes in Ames, Iowa from 79 property features
([Kaggle: House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)).
It is a leakage-free scikit-learn pipeline with tuned linear and boosted models, served in an interactive
Streamlit dashboard.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-f7931e)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)

---

## Dashboard

| Page | What it shows |
|---|---|
| **Market overview** | Filter by neighbourhood, year and quality. Shows KPIs, the price distribution, price vs living area, median price by neighbourhood and price by decade built. |
| **Price estimator** | Describe a house and get an estimate with an 80% range, *what-if* curves for quality and size, and the most similar past sales. |
| **Model performance** | Comparison of all models (cross-validation and holdout), predicted vs actual, error distribution, permutation importance and error by neighbourhood. |
| **Batch predictions** | Upload a CSV (or use the Kaggle test set) and download the predictions. |

## Results

All models were tuned with 5-fold randomized search on 80% of the labelled data. The table shows each model's
score on the **20% holdout**, which was not used for training, tuning or model selection.
RMSLE is the Kaggle competition metric: the RMSE of log prices, where lower is better.

| Model | CV RMSLE (mean ± SD) | Holdout RMSLE | Holdout MAE | Holdout MAPE | Holdout R² |
|---|---|---|---|---|---|
| **Blend (ElasticNet + XGBoost + LightGBM)** | **0.1107 ± 0.0122** | 0.1009 | **$12,940** | **7.3%** | **0.937** |
| Lasso | 0.1137 ± 0.0119 | 0.0999 | $13,940 | 7.5% | 0.929 |
| ElasticNet | 0.1137 ± 0.0119 | 0.1000 | $13,953 | 7.5% | 0.929 |
| Ridge | 0.1158 ± 0.0119 | 0.1012 | $14,054 | 7.6% | 0.928 |
| XGBoost | 0.1160 ± 0.0104 | 0.1076 | $13,526 | 7.8% | 0.932 |
| LightGBM | 0.1168 ± 0.0111 | 0.1103 | $13,375 | 7.8% | 0.934 |
| Linear Regression | 0.1219 ± 0.0124 | 0.1154 | $15,037 | 8.5% | 0.920 |
| Random Forest | 0.1309 ± 0.0127 | 0.1251 | $15,004 | 8.7% | 0.906 |

The blend was chosen **by cross-validation, before looking at the holdout**. On the holdout, Lasso and ElasticNet
are equally good on RMSLE; the differences between the top four models are within noise. The most important
inputs (permutation importance) are living area, overall quality, basement area, first-floor area and year built.

## Method

**Changes from the first version.** The original notebook is kept in
[`notebooks/01_exploratory_analysis_original.ipynb`](notebooks/01_exploratory_analysis_original.ipynb).

- **Data leakage removed.** The original merged the training and test sets, then imputed (KNN), encoded and
  log-transformed them together, so test rows influenced the training features. Every learned step now sits inside
  a scikit-learn `Pipeline` and is fitted on training folds only.
- **Domain-aware missing values.** In this dataset "NA" usually means the feature is absent (no garage, pool or
  basement). These become a "None" category or zero instead of being imputed. Lot frontage is filled with the
  neighbourhood median learned from the training data.
- **Features.** Total floor area, total bathrooms, porch area, house, remodel and garage age, presence flags, and
  quality × living area. Quality ratings (Ex/Gd/TA/Fa/Po) are encoded as ordinal numbers. Skewed areas and the
  target are log-transformed.
- **Outliers.** Two partial sales (over 4,000 sq ft, under $300k), flagged by the dataset's author, are removed
  from the training data only.
- **Honest evaluation.** A stratified 20% holdout is set aside first. Every model is tuned with the same
  cross-validation folds. Metrics are reported in log terms (RMSLE) and in dollars (MAE, MAPE). A metric bug was
  also fixed: the old PCA section printed MSE under the label "RMSE".
- **PCA dropped.** In the first version it lowered accuracy and made the model harder to interpret.
- **Deployable.** The model is a single fitted pipeline file (`models/house_price_model.joblib`), with a CLI, tests
  and the Streamlit app.

## Project structure

```
├── streamlit_app.py                # Dashboard (entry point for Streamlit Cloud)
├── src/house_price/
│   ├── config.py                   # Paths and constants
│   ├── features.py                 # Feature engineering and preprocessing pipeline
│   ├── models.py                   # Candidate models and search spaces
│   ├── train.py                    # Train, compare, select, save
│   └── predict.py                  # Load the model, predict (CLI too)
├── data/raw/                       # Kaggle train/test CSVs and data description
├── models/                         # Trained model, metrics, comparison, importance
├── reports/kaggle_submission.csv   # Predictions for the Kaggle test set
├── notebooks/                      # Original exploratory notebook
└── tests/                          # Pytest suite
```

## Quick start

```bash
git clone https://github.com/Jobmrtall/House-Price-Prediction-Using-Linear-Regression-Random-Forest-and-XGBoost.git
cd House-Price-Prediction-Using-Linear-Regression-Random-Forest-and-XGBoost
pip install -r requirements.txt

streamlit run streamlit_app.py                       # dashboard
PYTHONPATH=src python -m house_price.train           # retrain (about 15 minutes on 2 CPUs; --quick for 2)
PYTHONPATH=src python -m house_price.predict data/raw/test.csv predictions.csv
pip install pytest && pytest -q                      # tests
```

## Deploy to Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app**, choose this repository, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12, then **Deploy**.

## Limitations

- The sales are from 2006–2010 in one US city, so prices are not current and do not transfer to other markets.
- The 80% range comes from the spread of holdout errors. It is approximate and has the same width (in percent)
  for every house.
- Permutation importance shows what the model relies on, not what causes prices.

## Author

**Eyob Mulugeta**, Registered Nurse and MSc candidate in Public Health Data Science, Addis Ababa University.

Licensed under the [GNU AGPL-3.0](LICENSE).
