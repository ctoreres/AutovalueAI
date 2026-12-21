"""Batch price prediction script using the saved AutovalueAI model bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

FUEL_TYPES = ["octane", "hybrid", "petrol", "cng", "lpg", "diesel", "electric"]
LINEAR_MODELS = {"LinearRegression", "Ridge", "Lasso"}


def _parse_numeric(series: pd.Series) -> pd.Series:
    """Extract numeric values from strings like '89,000 km' or '1,500 cc'."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.replace(",", "", regex=False)
    extracted = cleaned.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def prepare_features(df_raw: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Transform raw car listing columns into the exact feature matrix expected by the bundle."""
    df = df_raw.copy()

    required_base = ["brand", "model", "year_of_manufacture", "fuel_type", "transmission"]
    missing = [c for c in required_base if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Support both preprocessed numeric columns and raw string columns
    if "kilometers_run_num" in df.columns:
        df["kilometers_run_num"] = pd.to_numeric(df["kilometers_run_num"], errors="coerce")
    elif "kilometers_run" in df.columns:
        df["kilometers_run_num"] = _parse_numeric(df["kilometers_run"])
    else:
        raise ValueError("Missing required column: 'kilometers_run_num' (or 'kilometers_run').")

    if "energy_capacity_cc" in df.columns:
        df["energy_capacity_cc"] = pd.to_numeric(df["energy_capacity_cc"], errors="coerce")
    elif "energy_capacity" in df.columns:
        df["energy_capacity_cc"] = _parse_numeric(df["energy_capacity"])
    else:
        raise ValueError("Missing required column: 'energy_capacity_cc' (or 'energy_capacity').")

    df["year_of_manufacture"] = pd.to_numeric(df["year_of_manufacture"], errors="coerce")
    df["energy_capacity_cc"] = df["energy_capacity_cc"].fillna(bundle["cc_median"])

    if df["year_of_manufacture"].isna().any() or df["kilometers_run_num"].isna().any():
        raise ValueError("Columns 'year_of_manufacture' and 'kilometers_run_num' must not contain NaN.")

    fuel = df["fuel_type"].fillna("").astype(str).str.lower()
    for f in FUEL_TYPES:
        df[f"is_{f}"] = fuel.str.contains(rf"\b{re.escape(f)}\b", regex=True).astype(int)
    df["is_manual"] = (df["transmission"].fillna("").astype(str).str.lower() == "manual").astype(int)

    for col in bundle["cat_cols"]:
        df[col] = df[col].fillna("Other").astype(str)
        if col in bundle["frequent_values"]:
            df[col] = df[col].where(df[col].isin(bundle["frequent_values"][col]), "Other")

    cols = bundle["num_cols"] + bundle["flag_cols"] + bundle["cat_cols"]
    X = pd.get_dummies(df[cols], columns=bundle["cat_cols"], dtype=float)
    X = X.reindex(columns=bundle["ohe_columns"], fill_value=0.0)
    return X


def predict_csv(csv_path: Path, bundle: dict, output_dir: Path) -> Path:
    """Load a CSV file, run predictions, and write `<stem>_predictions.csv`."""
    df_raw = pd.read_csv(csv_path)
    X = prepare_features(df_raw, bundle)

    if bundle.get("model_name") in LINEAR_MODELS and bundle.get("scaler") is not None:
        X_in = bundle["scaler"].transform(X)
    else:
        X_in = X

    preds_php = np.expm1(bundle["model"].predict(X_in)).round(0)

    df_out = df_raw.copy()
    df_out["predicted_php"] = preds_php

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{csv_path.stem}_predictions.csv"
    df_out.to_csv(out_path, index=False)

    print(f"\n[{csv_path.name}] -> {out_path} ({len(df_out)} rows)")
    preview_cols = [c for c in ["brand", "model", "year_of_manufacture", "predicted_php"] if c in df_out.columns]
    print(df_out[preview_cols].to_string(index=False))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict used-car prices from CSV files in a folder.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input"),
        help="Path to a CSV file or folder containing CSV files (default: data/input).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("models/best_model_bundle.joblib"),
        help="Path to saved joblib model bundle (default: models/best_model_bundle.joblib).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directory to write prediction CSVs (default: results/predictions).",
    )
    args = parser.parse_args()

    if not args.bundle.exists():
        raise FileNotFoundError(f"Model bundle not found: {args.bundle}")
    if not args.input.exists():
        raise FileNotFoundError(f"Input path not found: {args.input}")

    csv_files = [args.input] if args.input.is_file() else sorted(args.input.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in {args.input}")

    bundle = joblib.load(args.bundle)
    print(f"Loaded {bundle['model_name']} bundle from {args.bundle}")

    for csv_file in csv_files:
        predict_csv(csv_file, bundle, args.output_dir)


if __name__ == "__main__":
    main()
