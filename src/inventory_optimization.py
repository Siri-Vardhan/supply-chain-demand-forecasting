"""Inventory optimization utilities for M5 forecasting outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_LEAD_TIME_DAYS = 7
DEFAULT_SERVICE_LEVEL = 0.95
DEFAULT_Z_SCORE = 1.645

REQUIRED_RECOMMENDATION_COLUMNS = [
    "item_id",
    "store_id",
    "mean_daily_demand",
    "demand_std",
    "forecast_7d",
    "forecast_14d",
    "forecast_28d",
    "safety_stock",
    "reorder_point",
    "high_demand",
    "high_variability",
    "stockout_risk",
    "reorder_required",
]


def _validate_forecast_frame(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the input forecast frame includes the minimum columns needed for inventory decisions."""
    required = ["item_id", "store_id", "date", "sales", "prediction"]
    missing = [column for column in required if column not in forecast_df.columns]
    if missing:
        raise KeyError(f"Forecast input missing required columns: {missing}")

    df = forecast_df.loc[:, required].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["item_id", "store_id", "date"], kind="mergesort").reset_index(drop=True)
    return df


def build_inventory_recommendations(
    forecast_df: pd.DataFrame,
    *,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    service_level: float = DEFAULT_SERVICE_LEVEL,
    z_score: float = DEFAULT_Z_SCORE,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Convert item/store demand forecasts into lead-time inventory recommendations."""
    if lead_time_days <= 0:
        raise ValueError("lead_time_days must be positive.")
    if service_level <= 0 or service_level >= 1:
        raise ValueError("service_level must be between 0 and 1.")
    if z_score < 0:
        raise ValueError("z_score must be non-negative.")

    df = _validate_forecast_frame(forecast_df)
    if df.empty:
        raise ValueError("Forecast dataframe is empty; cannot build inventory recommendations.")

    rows: list[dict] = []
    for (item_id, store_id), group in df.groupby(["item_id", "store_id"], sort=False, observed=False):
        actual = group["sales"].astype(float).to_numpy()
        forecast = group["prediction"].astype(float).to_numpy()

        if actual.size == 0 or forecast.size == 0:
            continue

        mean_daily_demand = float(np.mean(actual))
        demand_std = float(np.std(actual, ddof=1)) if actual.size > 1 else 0.0
        forecast_7d = float(np.sum(forecast[:7])) if forecast.size >= 7 else float(np.sum(forecast))
        forecast_14d = float(np.sum(forecast[:14])) if forecast.size >= 14 else float(np.sum(forecast))
        forecast_28d = float(np.sum(forecast[:28])) if forecast.size >= 28 else float(np.sum(forecast))

        safety_stock = float(z_score * demand_std * np.sqrt(lead_time_days))
        reorder_point = float((mean_daily_demand * lead_time_days) + safety_stock)

        baseline_28d = max(mean_daily_demand * 28.0, 0.0)
        high_demand = bool(forecast_28d > baseline_28d)
        high_variability = bool(demand_std > max(mean_daily_demand, 0.0))
        stockout_risk = bool(forecast_7d > reorder_point)
        reorder_required = bool(forecast_7d > reorder_point)

        rows.append(
            {
                "item_id": item_id,
                "store_id": store_id,
                "mean_daily_demand": mean_daily_demand,
                "demand_std": demand_std,
                "forecast_7d": forecast_7d,
                "forecast_14d": forecast_14d,
                "forecast_28d": forecast_28d,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "high_demand": high_demand,
                "high_variability": high_variability,
                "stockout_risk": stockout_risk,
                "reorder_required": reorder_required,
            }
        )

    recommendations = pd.DataFrame(rows, columns=REQUIRED_RECOMMENDATION_COLUMNS)
    if recommendations.empty:
        raise ValueError("No item-store recommendations were produced.")

    validate_inventory_recommendations(recommendations)

    if output_path is not None:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        recommendations.to_parquet(target_path, index=False)

    return recommendations


def validate_inventory_recommendations(recommendations: pd.DataFrame) -> None:
    """Validate the generated inventory recommendations."""
    required = REQUIRED_RECOMMENDATION_COLUMNS
    missing = [column for column in required if column not in recommendations.columns]
    if missing:
        raise KeyError(f"Inventory recommendations missing required columns: {missing}")

    if recommendations.empty:
        raise ValueError("Inventory recommendations cannot be empty.")

    if recommendations[["item_id", "store_id"]].duplicated().any():
        raise ValueError("Inventory recommendations must contain exactly one row per item-store pair.")

    non_negative_columns = [
        "mean_daily_demand",
        "demand_std",
        "forecast_7d",
        "forecast_14d",
        "forecast_28d",
        "safety_stock",
        "reorder_point",
    ]
    invalid_non_negative = recommendations[non_negative_columns].lt(0).any()
    if invalid_non_negative.any():
        bad_columns = invalid_non_negative[invalid_non_negative].index.tolist()
        raise ValueError(f"Negative inventory values detected in columns: {bad_columns}")

    if recommendations["safety_stock"].lt(0).any():
        raise ValueError("Safety stock cannot be negative.")
    if recommendations["reorder_point"].lt(0).any():
        raise ValueError("Reorder point cannot be negative.")

    if recommendations[required].isna().any().any():
        raise ValueError("Inventory recommendation output contains NaN values.")

    if recommendations["item_id"].isna().any() or recommendations["store_id"].isna().any():
        raise ValueError("Item/store identifiers cannot be NaN.")

    if len(recommendations) != len(recommendations[["item_id", "store_id"]].drop_duplicates()):
        raise ValueError("Inventory recommendation rows do not match the expected item-store unique count.")


if __name__ == "__main__":
    synthetic_dates = pd.date_range("2024-01-01", periods=28, freq="D")
    synthetic_df = pd.DataFrame(
        {
            "item_id": ["A", "A", "B", "B"] * 14,
            "store_id": ["S1", "S2", "S1", "S2"] * 14,
            "date": list(synthetic_dates) * 2,
            "sales": [
                10, 12, 11, 13, 9, 15, 14, 12, 11, 10, 9, 12, 13, 10,
                8, 9, 7, 8, 6, 9, 10, 11, 12, 13, 11, 10, 9, 8,
                15, 16, 14, 17, 18, 16, 15, 14, 13, 12, 15, 14, 16, 17,
                18, 16, 15, 14, 13, 12, 16, 15, 17, 18, 17, 16, 15, 14,
            ],
            "prediction": [
                10.5, 11.2, 10.8, 12.3, 11.0, 14.0, 13.4, 12.1, 10.9, 9.8,
                10.2, 11.5, 12.0, 11.1,
                8.1, 8.5, 7.8, 8.2, 7.1, 8.6, 9.4, 10.1, 11.0, 12.2, 11.8,
                10.5, 9.6, 8.4,
                15.1, 16.2, 15.3, 17.4, 16.8, 15.0, 14.6, 13.8, 12.9, 14.3,
                15.1, 16.0, 16.7, 17.2, 17.5, 16.6, 15.8, 14.7, 13.9, 15.2,
                16.1, 15.6, 17.0, 18.1, 17.2, 16.6, 15.7, 14.8,
            ],
        }
    )

    output_path = Path("data/processed/inventory/inventory_recommendations.parquet")
    recommendations = build_inventory_recommendations(
        synthetic_df,
        lead_time_days=7,
        service_level=0.95,
        z_score=1.645,
        output_path=output_path,
    )
    print(recommendations.head().to_string(index=False))
    print("rows=", len(recommendations))
