# Data ingestion and preprocessing utilities
# Add functions for cleaning raw supply chain datasets.
from pathlib import Path
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = PROJECT_ROOT / "data" / "raw"


def load_data():
    """Load all raw datasets."""

    calendar = pd.read_csv(RAW_DATA / "calendar.csv")
    sales = pd.read_csv(RAW_DATA / "sales_train_validation.csv")
    prices = pd.read_csv(RAW_DATA / "sell_prices.csv")
    submission = pd.read_csv(RAW_DATA / "sample_submission.csv")

    return calendar, sales, prices, submission
def transform_sales_to_long(sales):
    """
    Convert the sales table from wide format to long format.
    """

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
        value_name="sales"
    )

    return sales_long