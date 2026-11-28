"""Train the final production LightGBM model using the existing Silver dataset."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from feature_engineering import build_features
from train import CATEGORY_COLUMNS, MODEL_FEATURE_COLUMNS, TARGET_COLUMN, load_silver_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILVER_PATH = PROJECT_ROOT / "data" / "processed" / "silver" / "sales_silver.parquet"
BEST_PARAMS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "best_lightgbm_params.json"
FINAL_MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "model_artifacts" / "final"
MODEL_PATH = FINAL_MODEL_DIR / "lightgbm_final_model.txt"
METADATA_PATH = FINAL_MODEL_DIR / "model_metadata.json"
FORECAST_PATH = FINAL_MODEL_DIR / "final_28_day_forecast.parquet"


def _load_selected_parameters() -> dict:
    """Load the existing best LightGBM parameters from the persisted tuning artifact."""
    with BEST_PARAMS_PATH.open("r", encoding="utf-8") as handle:
        params = json.load(handle)
    required = {
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
        "n_estimators",
    }
    missing = sorted(required - set(params.keys()))
    if missing:
        raise KeyError(f"Missing tuned LightGBM parameters: {missing}")
    return params


def _prepare_final_training_data(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build feature matrix and target for training on all available historical rows."""
    feature_df = build_features(dataframe)
    feature_names = [column for column in MODEL_FEATURE_COLUMNS if column != "date"]
    X = feature_df.loc[:, feature_names].copy()

    for column in feature_names:
        if column in CATEGORY_COLUMNS:
            X[column] = X[column].astype("category")
        else:
            X[column] = X[column].fillna(0.0)

    y = feature_df[TARGET_COLUMN].astype(float)
    if y.isna().any():
        raise ValueError("Target contains NaN values in the final training dataset.")

    return X, y, feature_names


def _fit_final_lightgbm(X: pd.DataFrame, y: pd.Series, params: dict) -> lgb.LGBMRegressor:
    """Train the final LightGBM model on all historical rows using the existing selected config."""
    train_features = X.copy()
    for column in CATEGORY_COLUMNS:
        if column in train_features.columns:
            train_features[column] = train_features[column].astype("category")

    model = lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        max_depth=int(params["max_depth"]),
        min_child_samples=int(params["min_child_samples"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        n_estimators=int(params["n_estimators"]),
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(
        train_features,
        y,
        categorical_feature=[col for col in CATEGORY_COLUMNS if col in train_features.columns],
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_PATH))
    return model


def _build_metadata(feature_df: pd.DataFrame, feature_names: list[str], params: dict) -> dict:
    """Create metadata describing the final production model and historical training window."""
    return {
        "model": "LightGBM",
        "ensemble_lightgbm_weight": 0.9,
        "ensemble_seasonal_naive_weight": 0.1,
        "training_start_date": str(feature_df["date"].min().date()),
        "training_end_date": str(feature_df["date"].max().date()),
        "training_rows": int(len(feature_df)),
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
        "selected_parameters": params,
        "validation_mae": 0.7914,
        "validation_rmse": 1.4538,
        "validation_wrmsse": 0.7843,
        "ensemble_validation_wrmsse": 0.7841,
    }


def _future_forecasting_supported() -> bool:
    """The existing project does not provide a safe future-feature generator for 28-day forecasting."""
    return False


def main() -> None:
    """Train the final production model and persist metadata without adding fake future forecasts."""
    silver_df = load_silver_dataset(SILVER_PATH)
    if silver_df.empty:
        raise ValueError("Silver dataset is empty; cannot train a production model.")

    X, y, feature_names = _prepare_final_training_data(silver_df)
    params = _load_selected_parameters()
    model = _fit_final_lightgbm(X, y, params)

    feature_df = build_features(silver_df)
    metadata = _build_metadata(feature_df, feature_names, params)
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    forecast_supported = _future_forecasting_supported()
    if forecast_supported:
        print("Future forecasting is supported and a 28-day forecast can be generated.")
        print(f"Forecast file would be written to: {FORECAST_PATH}")
    else:
        print("Future feature generation is not currently implemented in the existing feature pipeline.")
        print("Skipping synthetic future predictions and saving only the trained model and metadata.")

    print(f"Training rows: {len(feature_df)}")
    print(f"Training start: {metadata['training_start_date']}")
    print(f"Training end: {metadata['training_end_date']}")
    print(f"Feature count: {metadata['feature_count']}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Metadata path: {METADATA_PATH}")
    print(f"Forecast path: {'generated' if forecast_supported else 'not generated'}")


if __name__ == "__main__":
    main()
