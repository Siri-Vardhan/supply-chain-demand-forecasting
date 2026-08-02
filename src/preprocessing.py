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