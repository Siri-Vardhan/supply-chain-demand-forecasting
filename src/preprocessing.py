# Data ingestion and preprocessing utilities for the M5 forecasting pipeline.
from pathlib import Path
import logging
from typing import Dict, Tuple

import pandas as pd

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
SILVER_FOLDER = PROCESSED_DATA / "silver"
SILVER_FILENAME = "sales_silver.parquet"


class DataValidationError(ValueError):
    """Raised when dataset validation detects a critical issue."""


def _ensure_silver_folder() -> None:
    """Create the silver data folder if it does not already exist."""

    SILVER_FOLDER.mkdir(parents=True, exist_ok=True)


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw M5 datasets from the project data directory.

    Returns:
        Tuple containing calendar, sales, prices, and submission DataFrames.
    """

    logger.info("Loading datasets...")
    calendar = pd.read_csv(RAW_DATA / "calendar.csv")
    sales = pd.read_csv(RAW_DATA / "sales_train_validation.csv")
    prices = pd.read_csv(RAW_DATA / "sell_prices.csv")
    submission = pd.read_csv(RAW_DATA / "sample_submission.csv")

    logger.info(
        "Loaded raw datasets: calendar=%s sales=%s prices=%s submission=%s",
        calendar.shape,
        sales.shape,
        prices.shape,
        submission.shape,
    )

    return calendar, sales, prices, submission


def transform_sales_to_long(sales: pd.DataFrame) -> pd.DataFrame:
    """Convert sales training data from wide format to long format.

    This step reshapes the sales table to a row-per-day format for each item-store pair.
    """

    logger.info("Transforming sales to long format...")
    id_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]

    sales_long = sales.melt(
        id_vars=id_columns,
        var_name="d",
        value_name="sales",
    )

    sales_long["sales"] = sales_long["sales"].astype("int16")
    sales_long["d"] = sales_long["d"].astype("category")

    for column in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        sales_long[column] = sales_long[column].astype("category")

    logger.info("Transformed sales to long format: %s", sales_long.shape)
    return sales_long


def merge_calendar(sales_long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Merge sales long data with calendar metadata."""

    logger.info("Merging calendar...")
    sales_calendar = sales_long.merge(
        calendar,
        on="d",
        how="left",
        validate="many_to_one",
    )

    logger.info("Merged calendar into sales: %s", sales_calendar.shape)
    return sales_calendar


def merge_prices(sales_calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Merge weekly selling prices into the combined sales dataset."""

    logger.info("Merging prices...")
    sales_final = sales_calendar.merge(
        prices,
        on=["item_id", "store_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )

    logger.info("Merged prices into sales: %s", sales_final.shape)
    return sales_final


def clean_product_lifecycle(sales_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Trim the dataset to the active sell-price lifecycle for each item-store pair.

    The M5 dataset reports prices only while products are actively sold. This step:
    1. identifies the first week with a valid sell_price for each item-store pair,
    2. identifies the last week with a valid sell_price,
    3. removes observations before the first valid price and after the last valid price,
    4. preserves missing prices within the active lifecycle,
    5. adds a business feature `is_available` to indicate active price availability.
    """

    logger.info("Cleaning lifecycle...")
    df = sales_dataframe.copy()
    price_rows = df.dropna(subset=["sell_price"])

    if price_rows.empty:
        logger.warning("No sell_price values found in the dataset.")
        df["is_available"] = 0
        return df

    lifecycle_ranges = (
        price_rows.groupby(["item_id", "store_id"])["wm_yr_wk"]
        .agg(first_price_wk="min", last_price_wk="max")
        .reset_index()
    )

    df = df.merge(lifecycle_ranges, on=["item_id", "store_id"], how="left")
    df = df.dropna(subset=["first_price_wk", "last_price_wk"]).copy()
    df = df[
        (df["wm_yr_wk"] >= df["first_price_wk"]) &
        (df["wm_yr_wk"] <= df["last_price_wk"])
    ].copy()

    df["is_available"] = df["sell_price"].notna().astype("int8")
    df.drop(columns=["first_price_wk", "last_price_wk"], inplace=True)

    logger.info("Cleaned product lifecycle: %s", df.shape)
    return df


def optimize_memory(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Optimize dataframe memory after all ETL transformations are complete."""

    logger.info("Optimizing memory...")
    df = dataframe.copy()

    for column in df.columns:
        dtype = df[column].dtype

        if dtype == "object":
            unique_ratio = df[column].nunique(dropna=False) / len(df[column])
            if unique_ratio < 0.5:
                df[column] = df[column].astype("category")
                logger.debug("Converted %s to category", column)

        elif pd.api.types.is_integer_dtype(dtype):
            df[column] = pd.to_numeric(df[column], downcast="integer")
            logger.debug("Downcasted integer %s to %s", column, df[column].dtype)

        elif pd.api.types.is_float_dtype(dtype):
            df[column] = pd.to_numeric(df[column], downcast="float")
            logger.debug("Downcasted float %s to %s", column, df[column].dtype)

    logger.info("Optimized memory usage: %s bytes", df.memory_usage(deep=True).sum())
    return df


def _format_validation_report(metrics: Dict[str, object]) -> str:
    """Build a human-readable validation report from metrics."""

    missing_by_column = metrics.get("missing_percentage_by_column", {})
    lines = [
        "==================================================",
        "DATASET VALIDATION REPORT",
        "==================================================",
        f"Rows: {metrics.get('shape', ('', ''))[0]}",
        f"Columns: {metrics.get('shape', ('', ''))[1]}",
        f"Memory Usage (bytes): {metrics.get('memory_usage_bytes')}",
        f"Duplicate Rows: {metrics.get('duplicate_count')}",
        f"Unique Products: {metrics.get('unique_products')}",
        f"Unique Stores: {metrics.get('unique_stores')}",
        f"Unique States: {metrics.get('unique_states')}",
        f"Unique Categories: {metrics.get('unique_categories')}",
        f"Unique Departments: {metrics.get('unique_departments')}",
        f"Date Range: {metrics.get('date_range')}",
        f"Week Range: {metrics.get('week_range')}",
        "Missing Percentage by Column:",
    ]
    for column, pct in missing_by_column.items():
        lines.append(f"  - {column}: {pct:.2f}%")

    lines.append("==================================================")
    return "\n".join(lines)


def validate_dataset(
    dataframe: pd.DataFrame,
    expected: Dict[str, int] = None,
) -> Dict[str, object]:
    """Validate the cleaned dataset and return structured metrics.

    Args:
        dataframe: The cleaned sales dataset.
        expected: Expected unique counts for products, stores, states, categories, and departments.

    Returns:
        A dictionary containing validation metrics and the formatted report string.

    Raises:
        DataValidationError: If a critical validation check fails.
    """

    if dataframe["sales"].isna().any():
        raise DataValidationError("Sales column contains null values.")

    duplicate_count = int(dataframe.duplicated().sum())
    if duplicate_count > 0:
        raise DataValidationError(f"Dataset contains {duplicate_count} duplicate rows.")

    required_columns = ["item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "wm_yr_wk"]
    missing_columns = [col for col in required_columns if col not in dataframe.columns]
    if missing_columns:
        raise DataValidationError(f"Missing required columns: {missing_columns}")

    metrics = {
        "shape": dataframe.shape,
        "memory_usage_bytes": int(dataframe.memory_usage(deep=True).sum()),
        "duplicate_count": duplicate_count,
        "missing_percentage_by_column": dataframe.isna().mean().mul(100).to_dict(),
        "missing_percentage": float(dataframe.isna().mean().mean() * 100),
        "unique_products": int(dataframe["item_id"].nunique()),
        "unique_stores": int(dataframe["store_id"].nunique()),
        "unique_states": int(dataframe["state_id"].nunique()),
        "unique_categories": int(dataframe["cat_id"].nunique()),
        "unique_departments": int(dataframe["dept_id"].nunique()),
        "date_range": (
            str(dataframe["date"].min()),
            str(dataframe["date"].max()),
        ),
        "week_range": (
            int(dataframe["wm_yr_wk"].min()),
            int(dataframe["wm_yr_wk"].max()),
        ),
    }

    if expected is not None:
        for key, expected_value in expected.items():
            actual = metrics.get(key)
            if actual != expected_value:
                raise DataValidationError(
                    f"Validation failed for {key}: expected {expected_value}, got {actual}."
                )

    metrics["report"] = _format_validation_report(metrics)
    logger.info("Validation complete.")
    logger.info("\n%s", metrics["report"])
    return metrics


def save_silver_dataset(
    dataframe: pd.DataFrame,
    filename: str = SILVER_FILENAME,
    overwrite: bool = False,
) -> Path:
    """Save the silver dataset to the processed silver data folder.

    Args:
        dataframe: Cleaned sales dataset.
        filename: The parquet filename to write.
        overwrite: If True, overwrite existing file.

    Returns:
        The path to the saved parquet file.
    """

    _ensure_silver_folder()
    output_path = SILVER_FOLDER / filename

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Silver dataset already exists at {output_path}. Use overwrite=True to replace it."
        )

    logger.info("Saving parquet... %s", output_path)
    dataframe.to_parquet(output_path, index=False)
    logger.info("Saved silver dataset to %s", output_path)
    return output_path


def build_silver_dataset(overwrite: bool = False) -> pd.DataFrame:
    """Build or load the silver supply chain sales dataset.

    Args:
        overwrite: If True, rerun the full ETL and overwrite the cached parquet.

    Returns:
        The final cleaned silver dataset as a pandas DataFrame.
    """

    _ensure_silver_folder()
    silver_path = SILVER_FOLDER / SILVER_FILENAME

    if silver_path.exists() and not overwrite:
        logger.info("Silver dataset exists; loading cached parquet from %s", silver_path)
        df = pd.read_parquet(silver_path)
        return df

    calendar, sales, prices, _ = load_data()
    expected_counts = {
        "unique_products": int(sales["item_id"].nunique()),
        "unique_stores": int(sales["store_id"].nunique()),
        "unique_states": int(sales["state_id"].nunique()),
        "unique_categories": int(sales["cat_id"].nunique()),
        "unique_departments": int(sales["dept_id"].nunique()),
    }

    sales_long = transform_sales_to_long(sales)
    sales_calendar = merge_calendar(sales_long, calendar)
    sales_with_prices = merge_prices(sales_calendar, prices)
    sales_clean = clean_product_lifecycle(sales_with_prices)
    sales_optimized = optimize_memory(sales_clean)
    validate_dataset(sales_optimized, expected=expected_counts)
    save_silver_dataset(sales_optimized, overwrite=overwrite)

    logger.info("Pipeline completed successfully.")
    return sales_optimized
