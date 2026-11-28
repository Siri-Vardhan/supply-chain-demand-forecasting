"""LightGBM hyperparameter tuning on a small controlled development subset."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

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
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILVER_PATH = PROJECT_ROOT / "data" / "processed" / "silver" / "sales_silver.parquet"
RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "lightgbm_tuning_results.csv"
BEST_PARAMS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation" / "best_lightgbm_params.json"

TRIAL_COUNT = 15
SEED = 42


def _prepare_fold_data(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_columns = [column for column in MODEL_FEATURE_COLUMNS if column != "date"]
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
    *,
    params: Dict[str, Any],
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    model = lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        max_depth=params["max_depth"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        n_estimators=params["n_estimators"],
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )

    cat_features = [column for column in CATEGORY_COLUMNS if column in X_train.columns]
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(50)],
        categorical_feature=cat_features,
    )
    predictions = np.maximum(model.predict(X_valid), 0.0)
    return model, predictions


def _evaluate_trial(
    subset_df: pd.DataFrame,
    *,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    folds = create_rolling_splits(subset_df, validation_days=28, n_folds=3)
    fold_metrics: List[Dict[str, float]] = []
    fold_wrmsse: List[float] = []
    trial_runtime = 0.0

    for fold in folds:
        train_df = fold["train"].copy()
        valid_df = fold["validation"].copy()
        X_train, X_valid = _prepare_fold_data(train_df, valid_df)
        y_train = train_df[TARGET_COLUMN].astype(float)
        y_valid = valid_df[TARGET_COLUMN].astype(float)

        start = time.perf_counter()
        _, predictions = _train_lightgbm(X_train, y_train, X_valid, y_valid, params=params)
        trial_runtime += time.perf_counter() - start

        metrics = evaluate_model(y_valid.to_numpy(), predictions)
        fold_metrics.append({
            "fold": fold["fold"],
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
        })

        try:
            valid_with_pred = valid_df.copy()
            valid_with_pred["prediction"] = np.clip(predictions, 0.0, None)
            wrmsse = compute_hierarchical_wrmsse(train_df, valid_with_pred, prediction_column="prediction")["overall"]
            fold_wrmsse.append(float(wrmsse))
        except Exception:
            fold_wrmsse.append(np.nan)

    avg_mae = float(np.mean([m["mae"] for m in fold_metrics]))
    avg_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
    avg_wrmsse = float(np.nanmean(fold_wrmsse)) if len(fold_wrmsse) and np.isfinite(np.nanmean(fold_wrmsse)) else np.nan

    return {
        "trial_runtime_sec": float(trial_runtime),
        "avg_mae": avg_mae,
        "avg_rmse": avg_rmse,
        "avg_wrmsse": avg_wrmsse,
        "params": params,
    }


def _baseline_lightgbm(subset_df: pd.DataFrame) -> Dict[str, float]:
    params = {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "n_estimators": 400,
    }
    return _evaluate_trial(subset_df, params=params)


def _draw_params(rng: random.Random) -> Dict[str, Any]:
    return {
        "learning_rate": round(rng.uniform(0.01, 0.10), 4),
        "num_leaves": int(rng.randint(15, 100)),
        "max_depth": int(rng.randint(3, 12)),
        "min_child_samples": int(rng.randint(10, 100)),
        "subsample": round(rng.uniform(0.7, 1.0), 4),
        "colsample_bytree": round(rng.uniform(0.7, 1.0), 4),
        "reg_alpha": round(rng.uniform(0.0, 2.0), 4),
        "reg_lambda": round(rng.uniform(0.0, 5.0), 4),
        "n_estimators": int(rng.randint(200, 800)),
    }


def run_tuning() -> Dict[str, Any]:
    silver_df = load_silver_dataset(SILVER_PATH)
    subset_df = create_development_subset(silver_df, max_item_store_pairs=100, max_days=365)
    feature_df = build_features(subset_df)

    baseline = _baseline_lightgbm(feature_df)
    rng = random.Random(SEED)
    trials: List[Dict[str, Any]] = []
    total_runtime = 0.0

    for trial_index in range(1, TRIAL_COUNT + 1):
        params = _draw_params(rng)
        trial_result = _evaluate_trial(feature_df, params=params)
        trial_result["trial"] = trial_index
        total_runtime += trial_result["trial_runtime_sec"]
        trials.append(trial_result)
        print(
            f"Trial {trial_index}/{TRIAL_COUNT} | params={params} | MAE={trial_result['avg_mae']:.4f} | "
            f"RMSE={trial_result['avg_rmse']:.4f} | WRMSSE={trial_result['avg_wrmsse'] if np.isfinite(trial_result['avg_wrmsse']) else 'N/A'} | "
            f"Runtime={trial_result['trial_runtime_sec']:.2f}s"
        )

    results_df = pd.DataFrame(
        [
            {
                "trial": record["trial"],
                "learning_rate": record["params"]["learning_rate"],
                "num_leaves": record["params"]["num_leaves"],
                "max_depth": record["params"]["max_depth"],
                "min_child_samples": record["params"]["min_child_samples"],
                "subsample": record["params"]["subsample"],
                "colsample_bytree": record["params"]["colsample_bytree"],
                "reg_alpha": record["params"]["reg_alpha"],
                "reg_lambda": record["params"]["reg_lambda"],
                "n_estimators": record["params"]["n_estimators"],
                "avg_mae": record["avg_mae"],
                "avg_rmse": record["avg_rmse"],
                "avg_wrmsse": record["avg_wrmsse"],
                "runtime_sec": record["trial_runtime_sec"],
            }
            for record in trials
        ]
    )
    if results_df.empty:
        raise ValueError("No tuning trials were completed.")

    if results_df["avg_wrmsse"].notna().any():
        results_df = results_df.sort_values(["avg_wrmsse", "avg_mae", "avg_rmse"], na_position="last", kind="mergesort").reset_index(drop=True)
    else:
        results_df = results_df.sort_values(["avg_mae", "avg_rmse"], na_position="last", kind="mergesort").reset_index(drop=True)
    best = results_df.iloc[0].to_dict()
    best_params = {
        "learning_rate": float(best["learning_rate"]),
        "num_leaves": int(best["num_leaves"]),
        "max_depth": int(best["max_depth"]),
        "min_child_samples": int(best["min_child_samples"]),
        "subsample": float(best["subsample"]),
        "colsample_bytree": float(best["colsample_bytree"]),
        "reg_alpha": float(best["reg_alpha"]),
        "reg_lambda": float(best["reg_lambda"]),
        "n_estimators": int(best["n_estimators"]),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)

    mae_improvement = 0.0 if baseline["avg_mae"] == 0 else ((baseline["avg_mae"] - best["avg_mae"]) / baseline["avg_mae"]) * 100.0
    rmse_improvement = 0.0 if baseline["avg_rmse"] == 0 else ((baseline["avg_rmse"] - best["avg_rmse"]) / baseline["avg_rmse"]) * 100.0

    print("\nBest parameters:")
    print(json.dumps(best_params, indent=2))
    print(f"Best average MAE: {best['avg_mae']:.4f}")
    print(f"Best average RMSE: {best['avg_rmse']:.4f}")
    print(f"Best average WRMSSE: {best['avg_wrmsse'] if pd.notna(best['avg_wrmsse']) else 'N/A'}")
    print(
        f"Baseline LightGBM metrics: MAE={baseline['avg_mae']:.4f}, RMSE={baseline['avg_rmse']:.4f}, "
        f"WRMSSE={baseline['avg_wrmsse'] if pd.notna(baseline['avg_wrmsse']) else 'N/A'}"
    )
    print(f"MAE improvement over baseline: {mae_improvement:.2f}%")
    print(f"RMSE improvement over baseline: {rmse_improvement:.2f}%")
    print(f"Total tuning runtime: {total_runtime:.2f}s")
    print(f"Trials completed: {len(trials)}")

    return {
        "best_params": best_params,
        "best_avg_mae": best["avg_mae"],
        "best_avg_rmse": best["avg_rmse"],
        "best_avg_wrmsse": best["avg_wrmsse"],
        "baseline": baseline,
        "mae_improvement_pct": mae_improvement,
        "rmse_improvement_pct": rmse_improvement,
        "total_runtime_sec": total_runtime,
        "trials_completed": len(trials),
        "results_path": str(RESULTS_PATH),
        "best_params_path": str(BEST_PARAMS_PATH),
    }


if __name__ == "__main__":
    run_tuning()
