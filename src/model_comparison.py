"""Controlled comparison of LightGBM, XGBoost, and CatBoost on a small M5 subset."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

import lightgbm as lgb
from catboost import CatBoostRegressor, Pool
from xgboost import XGBRegressor

from evaluate import compute_hierarchical_wrmsse, evaluate_model
from feature_engineering import build_features
from train import (
    CATEGORY_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    TARGET_COLUMN,
    create_development_subset,
    create_rolling_splits,
    load_silver_dataset,
    seasonal_naive_predict,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILVER_PATH = PROJECT_ROOT / "data" / "processed" / "silver" / "sales_silver.parquet"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "model_comparison.csv"


def _apply_model_specific_preprocessing(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    *,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare inputs for the specific boosting model while keeping the same feature set."""
    train_df = X_train.copy()
    valid_df = X_valid.copy()

    for column in train_df.columns:
        if column in CATEGORY_COLUMNS:
            train_df[column] = train_df[column].astype("category")
            valid_df[column] = valid_df[column].astype("category")
        else:
            train_df[column] = train_df[column].fillna(0.0)
            valid_df[column] = valid_df[column].fillna(0.0)

    if model_name == "XGBoost":
        for column in CATEGORY_COLUMNS:
            if column in train_df.columns:
                train_df[column] = train_df[column].astype(str).astype("category")
                valid_df[column] = valid_df[column].astype(str).astype("category")
        return train_df, valid_df

    return train_df, valid_df


def _train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    model = lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        learning_rate=0.05,
        num_leaves=31,
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )

    train_features = X_train.copy()
    valid_features = X_valid.copy()
    for column in CATEGORY_COLUMNS:
        if column in train_features.columns:
            train_features[column] = train_features[column].astype("category")
            valid_features[column] = valid_features[column].astype("category")
            train_categories = train_features[column].cat.categories
            valid_features[column] = valid_features[column].cat.set_categories(train_categories)

    model.fit(
        train_features,
        y_train,
        eval_set=[(valid_features, y_valid)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(50)],
        categorical_feature=[col for col in CATEGORY_COLUMNS if col in train_features.columns],
    )
    predictions = np.maximum(model.predict(valid_features), 0.0)
    return model, predictions


def _train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[XGBRegressor, np.ndarray]:
    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        learning_rate=0.05,
        n_estimators=400,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        enable_categorical=True,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )
    predictions = np.maximum(model.predict(X_valid), 0.0)
    return model, predictions


def _train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[CatBoostRegressor, np.ndarray]:
    cat_features = [col for col in CATEGORY_COLUMNS if col in X_train.columns]
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    model = CatBoostRegressor(
        iterations=400,
        learning_rate=0.05,
        depth=8,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=50, verbose=False)
    predictions = np.maximum(model.predict(valid_pool), 0.0)
    return model, predictions


def _compute_wrmsse_for_model(train_df: pd.DataFrame, valid_df: pd.DataFrame, *, prediction_column: str, model_name: str) -> float:
    prediction_df = valid_df.copy()
    prediction_df[prediction_column] = np.clip(prediction_df[prediction_column].astype(float), 0.0, None)
    wrmsse_result = compute_hierarchical_wrmsse(train_df, prediction_df, prediction_column=prediction_column)
    return float(wrmsse_result["overall"])


def compare_models() -> pd.DataFrame:
    silver_df = load_silver_dataset(SILVER_PATH)
    subset = create_development_subset(silver_df, max_item_store_pairs=100, max_days=365)
    feature_df = build_features(subset)

    folds = create_rolling_splits(feature_df, validation_days=28, n_folds=3)
    model_names = ["LightGBM", "XGBoost", "CatBoost"]
    records: List[Dict[str, object]] = []

    for model_name in model_names:
        fold_metrics: List[Dict[str, float]] = []
        fold_times: List[float] = []
        wrmsse_values: List[float] = []

        for fold in folds:
            train_df = fold["train"].copy()
            valid_df = fold["validation"].copy()
            feature_columns = [col for col in MODEL_FEATURE_COLUMNS if col != "date"]

            X_train = train_df.loc[:, feature_columns].copy()
            X_valid = valid_df.loc[:, feature_columns].copy()
            y_train = train_df[TARGET_COLUMN].astype(float)
            y_valid = valid_df[TARGET_COLUMN].astype(float)

            X_train, X_valid = _apply_model_specific_preprocessing(X_train, X_valid, model_name=model_name)

            start = time.perf_counter()
            if model_name == "LightGBM":
                model, predictions = _train_lightgbm(X_train, y_train, X_valid, y_valid)
            elif model_name == "XGBoost":
                model, predictions = _train_xgboost(X_train, y_train, X_valid, y_valid)
            else:
                model, predictions = _train_catboost(X_train, y_train, X_valid, y_valid)
            runtime_sec = time.perf_counter() - start

            metrics = evaluate_model(y_valid.to_numpy(), predictions)
            fold_metrics.append({
                "fold": fold["fold"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "runtime_sec": runtime_sec,
            })
            fold_times.append(runtime_sec)
            print(f"{model_name} | Fold {fold['fold']} | MAE={metrics['mae']:.4f} | RMSE={metrics['rmse']:.4f} | Runtime={runtime_sec:.2f}s")

            valid_with_prediction = valid_df.copy()
            valid_with_prediction["prediction"] = np.clip(predictions, 0.0, None)
            fold_wrmsse = _compute_wrmsse_for_model(train_df, valid_with_prediction, prediction_column="prediction", model_name=model_name)
            wrmsse_values.append(fold_wrmsse)
            print(f"{model_name} | Fold {fold['fold']} WRMSSE={fold_wrmsse:.4f}")

        summary = {
            "model": model_name,
            "record_type": "summary",
            "fold": "avg",
            "mae": float(np.mean([item["mae"] for item in fold_metrics])),
            "rmse": float(np.mean([item["rmse"] for item in fold_metrics])),
            "runtime_sec": float(np.mean(fold_times)),
            "wrmsse": float(np.mean(wrmsse_values)) if wrmsse_values else np.nan,
        }
        records.extend({
            "model": model_name,
            "record_type": "fold",
            "fold": item["fold"],
            "mae": float(item["mae"]),
            "rmse": float(item["rmse"]),
            "runtime_sec": float(item["runtime_sec"]),
            "wrmsse": np.nan,
        } for item in fold_metrics)
        records.append(summary)

    comparison = pd.DataFrame(records)
    if not comparison.empty:
        comparison = comparison.sort_values(["record_type", "mae", "rmse"], ascending=[True, True, True], kind="mergesort").reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved comparison CSV to {OUTPUT_PATH}")
    return comparison


if __name__ == "__main__":
    comparison_df = compare_models()
    print("\nComparison summary:")
    print(comparison_df.to_string(index=False))
