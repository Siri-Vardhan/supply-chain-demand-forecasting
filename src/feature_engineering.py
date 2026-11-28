"""Leakage-safe feature engineering for the M5 demand data."""

from __future__ import annotations

import pandas as pd


def _add_series_key(dataframe: pd.DataFrame) -> pd.Series:
    item = dataframe["item_id"].astype(str) if "item_id" in dataframe else ""
    store = dataframe["store_id"].astype(str) if "store_id" in dataframe else ""
    return item + "|" + store


def _to_datetime(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    if "date" not in result:
        raise ValueError("Feature frame must contain a 'date' column.")
    result["_date"] = pd.to_datetime(result["date"], format="%d-%m-%Y", errors="coerce")
    if result["_date"].isna().all():
        result["_date"] = pd.to_datetime(result["date"], errors="coerce")
    if result["_date"].isna().any():
        raise ValueError("Feature frame contains invalid dates.")
    return result


def create_calendar_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = _to_datetime(dataframe)
    result["day_of_week"] = result["_date"].dt.dayofweek.astype("int16")
    result["week_of_year"] = result["_date"].dt.isocalendar().week.astype("int16")
    result["month"] = result["_date"].dt.month.astype("int16")
    result["quarter"] = result["_date"].dt.quarter.astype("int16")
    result["year"] = result["_date"].dt.year.astype("int16")
    result["is_weekend"] = result["day_of_week"].isin([5, 6]).astype("int8")
    return result.drop(columns="_date")


def create_lag_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.sort_values(["item_id", "store_id", "_date"] if "_date" in dataframe else ["item_id", "store_id", "date"]).copy()
    key = _add_series_key(result)
    for lag in (7, 14, 28):
        result[f"lag_{lag}"] = result.groupby(key, sort=False)["sales"].shift(lag)
    return result


def create_rolling_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    key = _add_series_key(result)
    sales = result.groupby(key, sort=False)["sales"].shift(1)
    for window in (7, 14, 28):
        result[f"rolling_mean_{window}"] = sales.groupby(key, sort=False).transform(
            lambda values, w=window: values.rolling(w, min_periods=1).mean()
        )
    for window in (7, 28):
        result[f"rolling_std_{window}"] = sales.groupby(key, sort=False).transform(
            lambda values, w=window: values.rolling(w, min_periods=1).std().fillna(0)
        )
    return result


def create_price_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    if "sell_price" not in result:
        result["sell_price"] = 0.0

    key = _add_series_key(result)
    lag_price = result.groupby(key, sort=False)["sell_price"].shift(28)
    result["price_change"] = result["sell_price"] - lag_price
    result["price_ratio_to_previous_week"] = result["sell_price"].div(lag_price.replace(0, pd.NA))
    result["price_change"] = result["price_change"].fillna(0.0)
    result["price_ratio_to_previous_week"] = result["price_ratio_to_previous_week"].fillna(1.0)
    return result


def create_event_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    if "event_name_1" in result:
        result["event_indicator_1"] = result["event_name_1"].notna().astype("int8")
    else:
        result["event_indicator_1"] = 0
    if "event_name_2" in result:
        result["event_indicator_2"] = result["event_name_2"].notna().astype("int8")
    else:
        result["event_indicator_2"] = 0
    for column in ("snap_CA", "snap_TX", "snap_WI"):
        if column not in result:
            result[column] = 0
    return result


def build_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create chronological lag and rolling features without using the current target."""
    if dataframe.empty:
        return dataframe.copy()
    result = create_calendar_features(dataframe)
    date_column = result["_date"] if "_date" in result else pd.to_datetime(result["date"], format="%d-%m-%Y", errors="coerce")
    result["_date"] = date_column
    result = result.sort_values(["item_id", "store_id", "_date"]).copy()
    result = create_lag_features(result)
    result = create_rolling_features(result)
    result = create_price_features(result)
    result = create_event_features(result)
    return result.drop(columns="_date")


def validate_feature_frame(dataframe: pd.DataFrame) -> None:
    required = {"sales", "lag_7", "lag_14", "lag_28", "rolling_mean_7"}
    missing = sorted(required.difference(dataframe.columns))
    if missing:
        raise ValueError(f"Missing engineered features: {missing}")
