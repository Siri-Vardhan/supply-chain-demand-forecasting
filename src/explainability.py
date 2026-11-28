"""Lightweight SHAP explainability utilities for the persisted M5 LightGBM model."""

from __future__ import annotations

import pickle
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

try:
    import shap
except Exception:  # pragma: no cover
    shap = None

import lightgbm as lgb

from feature_engineering import build_features
from train import CATEGORY_COLUMNS, MODEL_FEATURE_COLUMNS

DEFAULT_MODEL_DIR = Path("data/processed/model_artifacts/full_run")
DEFAULT_FORECAST_PATH = Path("data/processed/model_artifacts/full_run/validation_predictions.parquet")
DEFAULT_SILVER_PATH = Path("data/processed/silver/sales_silver.parquet")
DEFAULT_SHAP_VALUES_PATH = Path("data/processed/evaluation/shap_values.parquet")
DEFAULT_IMPORTANCE_PATH = Path("data/processed/evaluation/shap_feature_importance.csv")
DEFAULT_SAMPLE_EXPLANATIONS_PATH = Path("data/processed/evaluation/shap_sample_explanations.csv")


def find_persisted_model(model_dir: str | Path = DEFAULT_MODEL_DIR) -> Path | None:
    """Locate the persisted LightGBM model in the full-run artifacts directory."""
    root = Path(model_dir)
    if not root.exists():
        return None

    candidates = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if lower_name.endswith((".model", ".txt", ".bin", ".pkl", ".joblib")):
            candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: (p.suffix.lower(), p.name.lower()))[0]


def load_lightgbm_model(model_dir: str | Path = DEFAULT_MODEL_DIR) -> lgb.Booster | Any | None:
    """Load the persisted LightGBM model, if present."""
    model_path = find_persisted_model(model_dir)
    if model_path is None:
        return None

    suffix = model_path.suffix.lower()
    try:
        if suffix in {".txt", ".bin", ".model"}:
            return lgb.Booster(model_file=str(model_path))
        if suffix == ".pkl":
            with model_path.open("rb") as handle:
                return pickle.load(handle)
        if suffix == ".joblib":
            if joblib is None:
                raise ImportError("joblib is required to load .joblib artifacts.")
            return joblib.load(model_path)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Failed to load persisted LightGBM model from {model_path}: {exc}") from exc

    return None


def load_validation_predictions(prediction_path: str | Path = DEFAULT_FORECAST_PATH) -> pd.DataFrame:
    """Load the persisted 28-day validation prediction artifact."""
    path = Path(prediction_path)
    if not path.exists():
        raise FileNotFoundError(f"Validation prediction artifact not found: {path}")
    df = pd.read_parquet(path)
    required = ["item_id", "store_id", "date", "sales", "prediction"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f"Prediction artifact missing required columns: {missing}")
    return df


def sample_validation_rows(
    predictions_df: pd.DataFrame,
    *,
    max_rows: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample a lightweight, reproducible subset of validation rows while preserving item/store/date structure."""
    if predictions_df.empty:
        raise ValueError("Validation prediction dataframe is empty.")
    sample_df = predictions_df.copy()
    if len(sample_df) > max_rows:
        sample_df = sample_df.sample(n=max_rows, random_state=random_state, replace=False)
    return sample_df.sort_values(["item_id", "store_id", "date"], kind="mergesort").reset_index(drop=True)


def _select_feature_columns(feature_df: pd.DataFrame) -> List[str]:
    columns = [column for column in MODEL_FEATURE_COLUMNS if column != "date"]
    missing = [column for column in columns if column not in feature_df.columns]
    if missing:
        raise KeyError(f"Feature frame missing required model feature columns: {missing}")
    return columns


def _build_sample_features(sample_predictions: pd.DataFrame) -> pd.DataFrame:
    """Build a small, leakage-safe feature subset for the sampled validation rows only."""
    silver_path = Path(DEFAULT_SILVER_PATH)
    if not silver_path.exists():
        raise FileNotFoundError(f"Silver dataset not found: {silver_path}")

    selected_keys = sample_predictions[["item_id", "store_id", "date"]].drop_duplicates()
    silver_df = pd.read_parquet(silver_path, columns=["item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "sales", "sell_price", "snap_CA", "snap_TX", "snap_WI", "event_name_1", "event_name_2"])
    silver_df["date"] = pd.to_datetime(silver_df["date"])
    selected = selected_keys.merge(silver_df, on=["item_id", "store_id", "date"], how="inner")
    if selected.empty:
        raise ValueError("No matching Silver rows found for the sampled validation rows.")

    feature_df = build_features(selected)
    feature_df = feature_df.merge(sample_predictions[["item_id", "store_id", "date", "prediction"]], on=["item_id", "store_id", "date"], how="inner")
    return feature_df


def _prepare_explainer_matrix(feature_df: pd.DataFrame) -> pd.DataFrame:
    model_columns = _select_feature_columns(feature_df)
    X = feature_df.loc[:, model_columns].copy()

    for column in CATEGORY_COLUMNS:
        if column in X.columns:
            X[column] = X[column].astype("category")
    for column in X.columns:
        if column not in CATEGORY_COLUMNS:
            X[column] = X[column].fillna(0.0)
    return X


def compute_shap_values(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Compute SHAP values for a sampled LightGBM feature matrix."""
    if shap is None:
        raise ImportError("The 'shap' package is not installed. Install it to run SHAP explainability.")

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[0]
    if values is None:
        raise ValueError("SHAP values were not generated for the sample.")
    return np.asarray(values, dtype=float)


def _build_importance_table(shap_values: np.ndarray, feature_names: Sequence[str]) -> pd.DataFrame:
    importance = np.abs(np.asarray(shap_values, dtype=float)).mean(axis=0)
    importance_df = pd.DataFrame({"feature": list(feature_names), "mean_absolute_shap": importance})
    importance_df = importance_df.sort_values("mean_absolute_shap", ascending=False).reset_index(drop=True)
    importance_df["rank"] = np.arange(1, len(importance_df) + 1)
    return importance_df


def _build_local_explanations(
    sample_predictions: pd.DataFrame,
    shap_values: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    explanation_rows = []
    for idx, row in sample_predictions.reset_index(drop=True).iterrows():
        local = pd.DataFrame({"feature": feature_names, "shap": shap_values[idx]})
        local = local.sort_values("shap", key=lambda s: s.abs(), ascending=False)
        top_3 = local.head(3).reset_index(drop=True)
        explanation_rows.append(
            {
                "item_id": row["item_id"],
                "store_id": row["store_id"],
                "date": row["date"],
                "prediction": row["prediction"],
                "top_1_feature": top_3.iloc[0]["feature"],
                "top_1_shap": float(top_3.iloc[0]["shap"]),
                "top_2_feature": top_3.iloc[1]["feature"],
                "top_2_shap": float(top_3.iloc[1]["shap"]),
                "top_3_feature": top_3.iloc[2]["feature"],
                "top_3_shap": float(top_3.iloc[2]["shap"]),
            }
        )
    return pd.DataFrame(explanation_rows)


def validate_explainability_outputs(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    sample_predictions: pd.DataFrame,
    importance_df: pd.DataFrame,
    local_explanations: pd.DataFrame,
    shap_values_path: str | Path,
    importance_path: str | Path,
    local_path: str | Path,
) -> None:
    """Validate the SHAP outputs before persisting them."""
    if len(shap_values) != len(sample_predictions):
        raise ValueError(
            f"SHAP sample row count mismatch: found {len(shap_values)} SHAP rows for {len(sample_predictions)} predictions."
        )
    if np.isnan(shap_values).any() or np.isinf(shap_values).any():
        raise ValueError("SHAP values contain NaN or infinity.")
    if set(feature_names) != set(importance_df["feature"].tolist()):
        raise ValueError("SHAP feature names do not match the model feature names used in the importance table.")
    if (importance_df["mean_absolute_shap"] < 0).any():
        raise ValueError("Importance values must be non-negative.")

    for path in [shap_values_path, importance_path, local_path]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Expected output file missing: {path}")

    for column in ["item_id", "store_id", "date", "prediction"]:
        if column not in sample_predictions.columns:
            raise KeyError(f"Sample prediction dataframe missing required column: {column}")

    if not local_explanations.empty:
        for column in ["item_id", "store_id", "date", "prediction", "top_1_feature", "top_1_shap", "top_2_feature", "top_2_shap", "top_3_feature", "top_3_shap"]:
            if column not in local_explanations.columns:
                raise KeyError(f"Local explanation dataframe missing required column: {column}")

    sample_predictions = sample_predictions.reset_index(drop=True)
    for idx, row in sample_predictions.iterrows():
        if row["prediction"] != row["prediction"] or not np.isfinite(row["prediction"]):
            raise ValueError("Sampled prediction values contain NaN or non-finite values.")


def run_shap_explainability(
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    prediction_path: str | Path = DEFAULT_FORECAST_PATH,
    shap_values_path: str | Path = DEFAULT_SHAP_VALUES_PATH,
    importance_path: str | Path = DEFAULT_IMPORTANCE_PATH,
    local_path: str | Path = DEFAULT_SAMPLE_EXPLANATIONS_PATH,
    max_rows: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run the lightweight SHAP explainability workflow for the persisted LightGBM model, if available."""
    model = load_lightgbm_model(model_dir=model_dir)
    if model is None:
        return {
            "model_loaded": False,
            "reason": "No persisted LightGBM model was found in the full-run artifacts directory.",
            "sampled_rows": 0,
            "n_features": 0,
            "top_features": [],
            "validation_status": "SKIPPED",
            "runtime_seconds": 0.0,
            "memory_issue": "None",
        }

    start_time = perf_counter()
    prediction_df = load_validation_predictions(prediction_path)
    sample_df = sample_validation_rows(prediction_df, max_rows=max_rows, random_state=random_state)
    feature_df = _build_sample_features(sample_df)
    X = _prepare_explainer_matrix(feature_df)
    feature_names = list(X.columns)

    shap_values = compute_shap_values(model, X)
    importance_df = _build_importance_table(shap_values, feature_names)
    local_source = sample_df[["item_id", "store_id", "date", "prediction"]].copy()
    local_explanations = _build_local_explanations(local_source, shap_values, feature_names)

    shap_path = Path(shap_values_path)
    shap_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(shap_values, columns=feature_names).to_parquet(shap_path, index=False)

    importance_df[["feature", "mean_absolute_shap", "rank"]].to_csv(importance_path, index=False)
    local_explanations.to_csv(local_path, index=False)

    validate_explainability_outputs(
        shap_values,
        feature_names,
        sample_df,
        importance_df,
        local_explanations,
        shap_path,
        importance_path,
        local_path,
    )

    elapsed = perf_counter() - start_time
    return {
        "model_loaded": True,
        "sampled_rows": int(len(sample_df)),
        "n_features": len(feature_names),
        "top_features": importance_df.head(10).to_dict(orient="records"),
        "validation_status": "PASS",
        "runtime_seconds": float(elapsed),
        "memory_issue": "None",
    }


if __name__ == "__main__":
    status = run_shap_explainability()
    print(f"model_loaded={status['model_loaded']}")
    print(f"sampled_rows={status['sampled_rows']}")
    print(f"n_features={status['n_features']}")
    print(f"validation_status={status['validation_status']}")
    print(f"runtime_seconds={status['runtime_seconds']}")
    print(f"reason={status.get('reason', 'None')}")
    if status.get("top_features"):
        print("top_10_features=", status["top_features"])
