"""LightGBM + Seasonal Naive ensemble validation on a controlled M5 subset."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List

import lightgbm as lgb
import numpy as np
import pandas as pd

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
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "ensemble_results.csv"
BEST_PARAMS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "best_ensemble_params.json"

TESTED_WEIGHTS: List[float] = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def _prepare_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare the same feature matrix used by the controlled model comparison."""
    feature_columns = [col for col in MODEL_FEATURE_COLUMNS if col != "date"]
    X_train = train_df.loc[:, feature_columns].copy()
    X_valid = valid_df.loc[:, feature_columns].copy()

    for column in feature_columns:
        if column in CATEGORY_COLUMNS:
            X_train[column] = X_train[column].astype("category")
            X_valid[column] = X_valid[column].astype("category")
            train_categories = X_train[column].cat.categories
            X_valid[column] = X_valid[column].cat.set_categories(train_categories)
        else:
            X_train[column] = X_train[column].fillna(0.0)
            X_valid[column] = X_valid[column].fillna(0.0)

    return X_train, X_valid


def _train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    """Train the baseline LightGBM configuration used by the comparison experiment."""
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


def _compute_wrmsse(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    *,
    predictions: Iterable[float],
) -> float:
    """Compute WRMSSE for a validation frame and a prediction vector."""
    prediction_df = valid_df.copy()
    prediction_df["prediction"] = np.clip(np.asarray(list(predictions), dtype=float), 0.0, None)
    result = compute_hierarchical_wrmsse(train_df, prediction_df, prediction_column="prediction")
    return float(result["overall"])


def _average_metrics(records: List[Dict[str, float]]) -> Dict[str, float]:
    """Return the arithmetic mean of MAE, RMSE, and WRMSSE values."""
    if not records:
        raise ValueError("Cannot average empty metric records.")
    return {
        "avg_mae": float(np.mean([item["mae"] for item in records])),
        "avg_rmse": float(np.mean([item["rmse"] for item in records])),
        "avg_wrmsse": float(np.mean([item["wrmsse"] for item in records])),
    }


def validate_ensembles() -> tuple[pd.DataFrame, Dict[str, float | int | str]]:
    """Evaluate the weighted LightGBM + Seasonal Naive ensemble on 3 chronological folds."""
    silver_df = load_silver_dataset(SILVER_PATH)
    subset = create_development_subset(silver_df, max_item_store_pairs=100, max_days=365)
    feature_df = build_features(subset)
    folds = create_rolling_splits(feature_df, validation_days=28, n_folds=3)

    ensemble_records: List[Dict[str, object]] = []
    baseline_fold_metrics: List[Dict[str, float]] = []
    baseline_runtime: List[float] = []

    for fold in folds:
        train_df = fold["train"].copy()
        valid_df = fold["validation"].copy()
        y_valid = valid_df[TARGET_COLUMN].astype(float)

        X_train, X_valid = _prepare_features(train_df, valid_df)
        y_train = train_df[TARGET_COLUMN].astype(float)

        fold_start = time.perf_counter()
        model, lightgbm_predictions = _train_lightgbm(X_train, y_train, X_valid, y_valid)
        runtime_sec = time.perf_counter() - fold_start
        metrics = evaluate_model(y_valid.to_numpy(), lightgbm_predictions)
        baseline_fold_metrics.append({
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
            "wrmsse": float(_compute_wrmsse(train_df, valid_df, predictions=lightgbm_predictions)),
        })
        baseline_runtime.append(runtime_sec)

        seasonal_naive = seasonal_naive_predict(train_df, valid_df)

        for lgb_weight in TESTED_WEIGHTS:
            naive_weight = 1.0 - lgb_weight
            ensemble_prediction = (
                lgb_weight * np.asarray(lightgbm_predictions, dtype=float)
                + naive_weight * np.asarray(seasonal_naive, dtype=float)
            )
            ensemble_prediction = np.clip(ensemble_prediction, 0.0, None)

            metrics = evaluate_model(y_valid.to_numpy(), ensemble_prediction)
            wrmsse_value = _compute_wrmsse(train_df, valid_df, predictions=ensemble_prediction)

            ensemble_records.append(
                {
                    "model": "LightGBM + Seasonal Naive",
                    "lgb_weight": float(lgb_weight),
                    "naive_weight": float(naive_weight),
                    "fold": int(fold["fold"]),
                    "mae": float(metrics["mae"]),
                    "rmse": float(metrics["rmse"]),
                    "wrmsse": float(wrmsse_value),
                    "runtime_sec": float(runtime_sec),
                }
            )

    if not ensemble_records:
        raise RuntimeError("No ensemble validation results were produced.")

    df = pd.DataFrame(ensemble_records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["lgb_weight", "fold"], ascending=[False, True], kind="mergesort")
    df.to_csv(OUTPUT_PATH, index=False)

    summary_rows: List[Dict[str, float]] = []
    for lgb_weight in TESTED_WEIGHTS:
        rows = df[(df["lgb_weight"] == lgb_weight)].copy()
        metric_summary = _average_metrics(rows[["mae", "rmse", "wrmsse"]].to_dict("records"))
        summary_rows.append(
            {
                "lgb_weight": float(lgb_weight),
                "naive_weight": float(1.0 - lgb_weight),
                "avg_mae": metric_summary["avg_mae"],
                "avg_rmse": metric_summary["avg_rmse"],
                "avg_wrmsse": metric_summary["avg_wrmsse"],
            }
        )

    best_row = sorted(
        summary_rows,
        key=lambda row: (row["avg_wrmsse"], row["avg_mae"], row["avg_rmse"]),
    )[0]
    baseline_metrics = _average_metrics(baseline_fold_metrics)
    improvement_pct = 0.0 if baseline_metrics["avg_wrmsse"] == 0 else (
        (baseline_metrics["avg_wrmsse"] - best_row["avg_wrmsse"]) / baseline_metrics["avg_wrmsse"]
    ) * 100.0

    best_params = {
        "best_lgb_weight": float(best_row["lgb_weight"]),
        "best_naive_weight": float(best_row["naive_weight"]),
        "avg_mae": float(best_row["avg_mae"]),
        "avg_rmse": float(best_row["avg_rmse"]),
        "avg_wrmsse": float(best_row["avg_wrmsse"]),
    }
    BEST_PARAMS_PATH.write_text(json.dumps(best_params, indent=2))

    print("Weights tested: " + ", ".join(f"{weight:.1f}" for weight in TESTED_WEIGHTS))
    for row in summary_rows:
        print(
            f"Weight={row['lgb_weight']:.1f}/{row['naive_weight']:.1f} | "
            f"avg_MAE={row['avg_mae']:.4f} | avg_RMSE={row['avg_rmse']:.4f} | avg_WRMSSE={row['avg_wrmsse']:.4f}"
        )
    print(f"Baseline LightGBM avg_MAE={baseline_metrics['avg_mae']:.4f}")
    print(f"Baseline LightGBM avg_RMSE={baseline_metrics['avg_rmse']:.4f}")
    print(f"Baseline LightGBM avg_WRMSSE={baseline_metrics['avg_wrmsse']:.4f}")
    print(
        "Best ensemble: "
        f"LightGBM {best_row['lgb_weight']:.1f}, Seasonal Naive {best_row['naive_weight']:.1f} | "
        f"avg_MAE={best_row['avg_mae']:.4f} | avg_RMSE={best_row['avg_rmse']:.4f} | avg_WRMSSE={best_row['avg_wrmsse']:.4f}"
    )
    print(f"Improvement over LightGBM WRMSSE: {improvement_pct:.2f}%")
    print(f"Ensemble improves WRMSSE: {best_row['avg_wrmsse'] < baseline_metrics['avg_wrmsse']}")

    return df, best_params


if __name__ == "__main__":
    results_df, best_params = validate_ensembles()
    print(f"Saved ensemble results to {OUTPUT_PATH}")
    print(f"Saved best ensemble params to {BEST_PARAMS_PATH}")
    print(results_df.to_string(index=False))
