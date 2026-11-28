# Training utilities and constants shared by the forecasting experiments.

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


TARGET_COLUMN = "sales"
CATEGORY_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
MODEL_FEATURE_COLUMNS = [
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "price_ratio_to_previous_week",
    "item_id",
    "rolling_std_7",
    "rolling_std_28",
    "lag_7",
    "lag_14",
    "lag_28",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "dept_id",
    "store_id",
    "sell_price",
    "snap_CA",
    "snap_WI",
    "snap_TX",
    "year",
    "event_indicator_1",
    "cat_id",
    "price_change",
    "month",
    "state_id",
    "quarter",
    "event_indicator_2",
]


def load_silver_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Silver dataset not found: {path}")
    return pd.read_parquet(path)


def create_development_subset(
    dataframe: pd.DataFrame,
    max_item_store_pairs: int = 12,
    max_days: int = 180,
) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe.copy()
    if "date" not in dataframe:
        raise ValueError("Dataset must contain a 'date' column.")

    result = dataframe.copy()
    result["_date"] = pd.to_datetime(result["date"], format="%d-%m-%Y", errors="coerce")
    if result["_date"].isna().all():
        result["_date"] = pd.to_datetime(result["date"], errors="coerce")
    result = result.dropna(subset=["_date"]).sort_values("_date")

    if {"item_id", "store_id"}.issubset(result.columns):
        pairs = result[["item_id", "store_id"]].drop_duplicates().head(max_item_store_pairs)
        result = result.merge(pairs, on=["item_id", "store_id"], how="inner")

    latest_date = result["_date"].max()
    earliest_date = latest_date - pd.Timedelta(days=max_days - 1)
    result = result[result["_date"] >= earliest_date].copy()
    return result.drop(columns="_date")


def create_rolling_splits(
    dataframe: pd.DataFrame,
    validation_days: int = 28,
    n_folds: int = 3,
) -> list[dict[str, pd.DataFrame]]:
    if dataframe.empty:
        raise ValueError("Cannot split an empty dataframe.")
    result = dataframe.copy()
    result["_date"] = pd.to_datetime(result["date"], format="%d-%m-%Y", errors="coerce")
    if result["_date"].isna().all():
        result["_date"] = pd.to_datetime(result["date"], errors="coerce")

    unique_dates = np.sort(result["_date"].dropna().unique())
    if len(unique_dates) < validation_days * (n_folds + 1):
        raise ValueError("Insufficient date range for the requested rolling splits.")

    folds = []
    for fold_index in range(n_folds):
        validation_end = unique_dates[-1 - fold_index * validation_days]
        validation_start = validation_end - pd.Timedelta(days=validation_days - 1)
        train = result[result["_date"] < validation_start].copy()
        validation = result[(result["_date"] >= validation_start) & (result["_date"] <= validation_end)].copy()
        folds.append({"train": train.drop(columns="_date"), "validation": validation.drop(columns="_date")})
    return folds


def seasonal_naive_predict(validation: pd.DataFrame, seasonality: int = 7) -> np.ndarray:
    if "lag_7" in validation:
        return np.clip(validation["lag_7"].fillna(0).to_numpy(dtype=float), 0, None)
    raise ValueError("Seasonal-naive predictions require lag_7.")
