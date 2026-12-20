"""Central configuration for AutovalueAI Phase 1 pipeline."""

from __future__ import annotations

from pathlib import Path

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "UsedCarInfo.csv"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CLEAN_DATA_PATH: Path = PROCESSED_DIR / "used_cars_clean.csv"
CLEANING_AUDIT_PATH: Path = PROCESSED_DIR / "cleaning_audit.csv"
FLAGGED_ROWS_PATH: Path = PROCESSED_DIR / "flagged_rows.csv"
SPLIT_INDICES_PATH: Path = PROCESSED_DIR / "split_indices.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EDA_SUMMARY_PATH: Path = REPORTS_DIR / "eda_summary.md"
EVAL_SUMMARY_PATH: Path = REPORTS_DIR / "evaluation_summary.md"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
MODEL_COMPARISON_PATH: Path = RESULTS_DIR / "model_comparison.csv"
PRICE_BAND_ERRORS_PATH: Path = RESULTS_DIR / "price_band_errors.csv"
CV_RESULTS_PATH: Path = RESULTS_DIR / "cv_results.csv"
TEST_PREDICTIONS_PATH: Path = RESULTS_DIR / "test_predictions.csv"
ABLATION_RESULTS_PATH: Path = RESULTS_DIR / "title_ablation.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model_pipeline.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# Currency conversion: Bangladeshi Taka (BDT) -> Philippine Peso (PHP)
# Set on 2026-12-20 from mid-market reference (1 BDT ~ 0.51-0.52 PHP).
# Update this single constant if a different rate is confirmed before rerunning.
BDT_TO_PHP: float = 0.515
BDT_TO_PHP_AS_OF: str = "2026-12-20"

# Reproducibility & splitting
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
N_PRICE_QUANTILE_BINS: int = 10
N_CV_FOLDS: int = 5

# Dataset snapshot year (car_age = REFERENCE_YEAR - year_of_manufacture)
REFERENCE_YEAR: int = 2026

# Cleaning thresholds
YEAR_MIN_VALID: int = 1990
YEAR_MAX_VALID: int = 2025
CC_MIN_VALID: int = 660
CC_MAX_VALID: int = 6000
KM_CAP_SOFT: int = 500_000
PRICE_MIN_BDT: float = 200_000.0
PEER_MIN_MODEL_COUNT: int = 10
PEER_HIGH_PRICE_RATIO: float = 5.0
PEER_YEAR_WINDOW: int = 3
PEER_MIN_YEAR_COUNT: int = 3
PEER_LOW_PRICE_RATIO: float = 0.20

# Feature engineering / rare-category thresholds
MIN_BRAND_FREQ: int = 10
MIN_MODEL_FREQ: int = 10
CATBOOST_MIN_MODEL_FREQ: int = 5

# Canonical fuel tokens extracted from comma-separated fuel_type
FUEL_TOKENS: tuple[str, ...] = (
    "octane",
    "hybrid",
    "petrol",
    "cng",
    "lpg",
    "diesel",
    "electric",
)

# Raw input columns accepted by the reusable prediction pipeline
STRUCTURED_INPUT_COLUMNS: tuple[str, ...] = (
    "brand",
    "model",
    "transmission",
    "fuel_type",
    "year_of_manufacture",
    "energy_capacity",
    "kilometers_run",
)

TITLE_TRIM_COLUMNS: tuple[str, ...] = (
    "title_has_non_hybrid",
    "title_has_reg_year",
    "trim_push_start",
    "trim_sunroof",
    "trim_leather",
    "trim_premium",
    "trim_ex",
    "trim_7_seat",
    "trim_new_shape",
)

# Evaluation price bands in PHP
PRICE_BAND_EDGES_PHP: tuple[float, ...] = (0.0, 1_000_000.0, 3_000_000.0, 6_000_000.0, float("inf"))
PRICE_BAND_LABELS: tuple[str, ...] = ("<1M PHP", "1M-3M PHP", "3M-6M PHP", ">6M PHP")

# Model selection parameters
RMSE_TIEBREAK_REL_TOL: float = 0.01
OVERFIT_R2_GAP_WARN: float = 0.08


def ensure_output_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for directory in (PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, RESULTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
