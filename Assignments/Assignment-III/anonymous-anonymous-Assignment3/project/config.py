from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

PROJECT_DIR = Path(__file__).resolve().parent
SUBMISSION_DIR = PROJECT_DIR.parent
ASSIGNMENT_DIR = SUBMISSION_DIR.parent

TRAIN_PATH = ASSIGNMENT_DIR / "train.csv"
TEST_PATH = ASSIGNMENT_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = ASSIGNMENT_DIR / "sample_submission.csv"

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
MODELS_DIR = PROJECT_DIR / "models"
TOP_LEVEL_SUBMISSION_PATH = SUBMISSION_DIR / "submission.csv"

RANDOM_STATE = 42
HIGH_WAGE_QUANTILE = 0.75

SENSITIVE_COLS = ["gender", "race"]
CATEGORICAL_COLS = [
    "gender",
    "race",
    "marst",
    "sch",
    "empstat",
    "occ",
    "ind",
    "union",
    "region",
]
NUMERIC_COLS = ["age", "annhrs", "uhrswork", "wkswork1"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

EVAL_SENSITIVE_COLS = ["gender", "race", "gender_race"]
