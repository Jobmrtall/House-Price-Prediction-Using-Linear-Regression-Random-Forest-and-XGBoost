"""Project paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "house_price_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"
HOLDOUT_PATH = MODELS_DIR / "holdout_predictions.csv"
IMPORTANCE_PATH = MODELS_DIR / "permutation_importance.csv"
SUBMISSION_PATH = REPORTS_DIR / "kaggle_submission.csv"

TARGET = "SalePrice"
ID_COL = "Id"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
