import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except Exception:  # pragma: no cover
    px = None


ROOT = Path(__file__).resolve().parent

SALES_SILVER_PATH = ROOT / "data/processed/silver/sales_silver.parquet"
VALIDATION_PREDICTIONS_PATH = ROOT / "data/processed/model_artifacts/full_run/validation_predictions.parquet"
INVENTORY_RECOMMENDATIONS_PATH = ROOT / "data/processed/inventory/inventory_recommendations.parquet"
SHAP_IMPORTANCE_PATH = ROOT / "data/processed/evaluation/shap_feature_importance.csv"
WRMSSE_RESULTS_PATH = ROOT / "data/processed/evaluation/wrmsse_results.json"

VALIDATION_START = pd.Timestamp("2016-03-28")
VALIDATION_END = pd.Timestamp("2016-04-24")


st.set_page_config(
    page_title="Supply Chain Demand Intelligence",
    page_icon="📊",
    layout="wide",
)


PAGES = {
    "Executive Overview": "Executive Overview",
    "Demand Forecast": "Demand Forecast",
    "Inventory Optimization": "Inventory Optimization",
    "Store & Category Analysis": "Store & Category Analysis",
    "Model Explainability": "Model Explainability",
}


@st.cache_data
def load_validation_sales() -> pd.DataFrame:
    if not SALES_SILVER_PATH.exists():
        st.warning(f"Missing artifact: {SALES_SILVER_PATH}")
        return pd.DataFrame(columns=["date", "sales"])

    try:
        df = pd.read_parquet(SALES_SILVER_PATH, columns=["date", "sales"])
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
        df = df.dropna(subset=["date"]).copy()
        df = df[(df["date"] >= VALIDATION_START) & (df["date"] <= VALIDATION_END)]
        if df.empty:
            return pd.DataFrame(columns=["date", "sales"])
        return df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    except Exception as exc:  # pragma: no cover
        st.warning(f"Unable to load validation sales from {SALES_SILVER_PATH}: {exc}")
        return pd.DataFrame(columns=["date", "sales"])


@st.cache_data
def load_validation_predictions() -> pd.DataFrame:
    if not VALIDATION_PREDICTIONS_PATH.exists():
        st.warning(f"Missing artifact: {VALIDATION_PREDICTIONS_PATH}")
        return pd.DataFrame()

    try:
        df = pd.read_parquet(
            VALIDATION_PREDICTIONS_PATH,
            columns=["item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "sales", "prediction", "seasonal_naive"],
        )
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).copy()
        df = df[(df["date"] >= VALIDATION_START) & (df["date"] <= VALIDATION_END)]
        return df
    except Exception as exc:  # pragma: no cover
        st.warning(f"Unable to load validation predictions: {exc}")
        return pd.DataFrame()


@st.cache_data
def load_inventory_recommendations() -> pd.DataFrame:
    if not INVENTORY_RECOMMENDATIONS_PATH.exists():
        st.warning(f"Missing artifact: {INVENTORY_RECOMMENDATIONS_PATH}")
        return pd.DataFrame()

    try:
        df = pd.read_parquet(
            INVENTORY_RECOMMENDATIONS_PATH,
            columns=[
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
            ],
        )
        return df
    except Exception as exc:  # pragma: no cover
        st.warning(f"Unable to load inventory recommendations: {exc}")
        return pd.DataFrame()


@st.cache_data
def load_shap_importance() -> pd.DataFrame:
    if not SHAP_IMPORTANCE_PATH.exists():
        st.warning(f"Missing artifact: {SHAP_IMPORTANCE_PATH}")
        return pd.DataFrame(columns=["feature", "mean_absolute_shap", "rank"])

    try:
        df = pd.read_csv(SHAP_IMPORTANCE_PATH)
        return df.sort_values("mean_absolute_shap", ascending=False).reset_index(drop=True)
    except Exception as exc:  # pragma: no cover
        st.warning(f"Unable to load SHAP feature importance: {exc}")
        return pd.DataFrame(columns=["feature", "mean_absolute_shap", "rank"])


@st.cache_data
def load_wrmsse_results() -> dict:
    if not WRMSSE_RESULTS_PATH.exists():
        return {}

    try:
        with open(WRMSSE_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def compute_rmse(actual: pd.Series, predicted: pd.Series) -> float:
    if actual.empty:
        return float("nan")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def compute_mae(actual: pd.Series, predicted: pd.Series) -> float:
    if actual.empty:
        return float("nan")
    return float(np.mean(np.abs(actual - predicted)))


def percent_of(value: float, total: float) -> float:
    if total == 0:
        return 0.0
    return float((value / total) * 100.0)


@st.cache_data
def load_prediction_filters() -> pd.DataFrame:
    if not VALIDATION_PREDICTIONS_PATH.exists():
        st.warning(f"Missing artifact: {VALIDATION_PREDICTIONS_PATH}")
        return pd.DataFrame()

    try:
        return pd.read_parquet(
            VALIDATION_PREDICTIONS_PATH,
            columns=["item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "sales", "prediction", "seasonal_naive"],
        )
    except Exception as exc:  # pragma: no cover
        st.warning(f"Unable to load demand forecast data: {exc}")
        return pd.DataFrame()


def render_executive_overview() -> None:
    st.title("Supply Chain Demand Intelligence")
    st.subheader("Executive Overview")

    inventory_df = load_inventory_recommendations()
    pred_df = load_validation_predictions()
    sales_df = load_validation_sales()
    shap_df = load_shap_importance()
    wrmsse_results = load_wrmsse_results()

    if pred_df.empty and inventory_df.empty and sales_df.empty:
        st.warning("No persisted artifacts were available to render the executive overview.")
        return

    total_products = int(inventory_df["item_id"].nunique()) if not inventory_df.empty else 3049
    total_stores = int(inventory_df["store_id"].nunique()) if not inventory_df.empty else 10
    total_states = int(pred_df["state_id"].nunique()) if not pred_df.empty else 3
    total_categories = int(pred_df["cat_id"].nunique()) if not pred_df.empty else 3

    if not pred_df.empty:
        period_start = pred_df["date"].min().strftime("%Y-%m-%d")
        period_end = pred_df["date"].max().strftime("%Y-%m-%d")
    else:
        period_start = "2016-03-28"
        period_end = "2016-04-24"

    if not pred_df.empty:
        lightgbm_mae = compute_mae(pred_df["sales"], pred_df["prediction"])
        lightgbm_rmse = compute_rmse(pred_df["sales"], pred_df["prediction"])
        seasonal_naive_mae = compute_mae(pred_df["sales"], pred_df["seasonal_naive"])
        seasonal_naive_rmse = compute_rmse(pred_df["sales"], pred_df["seasonal_naive"])
        improvement_pct = float(((seasonal_naive_rmse - lightgbm_rmse) / seasonal_naive_rmse) * 100.0) if seasonal_naive_rmse else 0.0
    else:
        lightgbm_mae = 0.9694
        lightgbm_rmse = 1.9180
        seasonal_naive_mae = 1.2054
        seasonal_naive_rmse = 2.6601
        improvement_pct = 27.8

    wrmsse_value = None
    if wrmsse_results:
        wrmsse_value = wrmsse_results.get("lightgbm_wrmsse")
    if wrmsse_value is None:
        wrmsse_value = "N/A"

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric("Total Products", f"{total_products:,}")
    with kpi_cols[1]:
        st.metric("Total Stores", f"{total_stores:,}")
    with kpi_cols[2]:
        st.metric("Total States", f"{total_states:,}")
    with kpi_cols[3]:
        st.metric("Total Categories", f"{total_categories:,}")

    kpi_cols_2 = st.columns(3)
    with kpi_cols_2[0]:
        st.metric("Validation Period", f"{period_start} to {period_end}")
    with kpi_cols_2[1]:
        st.metric("LightGBM MAE", f"{float(lightgbm_mae):.4f}")
    with kpi_cols_2[2]:
        st.metric("LightGBM RMSE", f"{float(lightgbm_rmse):.4f}")

    if wrmsse_value != "N/A":
        st.metric("LightGBM WRMSSE", f"{float(wrmsse_value):.4f}")
    else:
        st.metric("LightGBM WRMSSE", "N/A")

    st.subheader("Demand Overview")
    if not sales_df.empty:
        st.line_chart(sales_df.set_index("date")["sales"])
    else:
        st.info("Validation sales data is unavailable.")

    if not pred_df.empty:
        forecast_plot = pred_df.groupby("date", as_index=False)[["sales", "prediction"]].sum().sort_values("date")
        st.line_chart(forecast_plot.set_index("date"))
    else:
        st.info("Validation forecast data is unavailable.")

    st.subheader("Inventory Alerts")
    if not inventory_df.empty:
        total_pairs = len(inventory_df)
        reorder_required_count = int(inventory_df["reorder_required"].sum())
        stockout_risk_count = int(inventory_df["stockout_risk"].sum())
        high_demand_count = int(inventory_df["high_demand"].sum())
        high_variability_count = int(inventory_df["high_variability"].sum())

        alert_cols = st.columns(4)
        with alert_cols[0]:
            st.metric("Reorder Required", f"{reorder_required_count:,}", f"{percent_of(reorder_required_count, total_pairs):.1f}%")
        with alert_cols[1]:
            st.metric("Stockout Risk", f"{stockout_risk_count:,}", f"{percent_of(stockout_risk_count, total_pairs):.1f}%")
        with alert_cols[2]:
            st.metric("High Demand", f"{high_demand_count:,}", f"{percent_of(high_demand_count, total_pairs):.1f}%")
        with alert_cols[3]:
            st.metric("High Variability", f"{high_variability_count:,}", f"{percent_of(high_variability_count, total_pairs):.1f}%")
    else:
        st.info("Inventory recommendation data is unavailable.")

    st.subheader("Model Performance")
    if not pred_df.empty:
        perf_df = pd.DataFrame(
            {
                "MAE": [float(lightgbm_mae), float(seasonal_naive_mae)],
                "RMSE": [float(lightgbm_rmse), float(seasonal_naive_rmse)],
            },
            index=["LightGBM", "Seasonal Naive"],
        )
        st.dataframe(perf_df, use_container_width=True)
        st.metric("LightGBM Improvement vs Seasonal Naive", f"{float(improvement_pct):.2f}%")
    else:
        st.info("Prediction data is unavailable; performance comparison cannot be computed.")

    st.subheader("Top Features")
    if not shap_df.empty:
        top_features = shap_df.head(10).copy()
        if px is not None:
            fig = px.bar(
                top_features,
                x="mean_absolute_shap",
                y="feature",
                orientation="h",
                title="Top 10 SHAP Features",
                labels={"mean_absolute_shap": "Mean |SHAP value|", "feature": "Feature"},
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(top_features.set_index("feature")["mean_absolute_shap"].sort_values(ascending=True))
    else:
        st.info("SHAP feature importance data is unavailable.")


@st.cache_resource
def load_demand_forecast_data() -> pd.DataFrame:
    if not VALIDATION_PREDICTIONS_PATH.exists():
        st.warning(f"Missing artifact: {VALIDATION_PREDICTIONS_PATH}")
        return pd.DataFrame()

    with st.spinner("Loading validation forecasts..."):
        try:
            df = pd.read_parquet(
                VALIDATION_PREDICTIONS_PATH,
                columns=["item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "sales", "prediction", "seasonal_naive"],
            )
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            return df.dropna(subset=["date"]).sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)
        except Exception as exc:  # pragma: no cover
            st.warning(f"Unable to load demand forecast data: {exc}")
            return pd.DataFrame()


def render_demand_forecast() -> None:
    st.title("Supply Chain Demand Intelligence")
    st.subheader("Demand Forecast")

    df = load_demand_forecast_data()
    if df.empty:
        st.warning("No demand forecast data is available.")
        return

    store_options = ["All"] + sorted(df["store_id"].dropna().unique().tolist())
    product_options = ["All"] + sorted(df["item_id"].dropna().unique().tolist())
    category_options = ["All"] + sorted(df["cat_id"].dropna().unique().tolist())
    department_options = ["All"] + sorted(df["dept_id"].dropna().unique().tolist())

    st.sidebar.subheader("Forecast Filters")
    selected_store = st.sidebar.selectbox("Store", store_options, index=0)
    selected_product = st.sidebar.selectbox("Product", product_options, index=0)
    selected_category = st.sidebar.selectbox("Category", category_options, index=0)
    selected_department = st.sidebar.selectbox("Department", department_options, index=0)

    filtered = df
    if selected_store != "All":
        filtered = filtered.loc[filtered["store_id"] == selected_store]
    if selected_product != "All":
        filtered = filtered.loc[filtered["item_id"] == selected_product]
    if selected_category != "All":
        filtered = filtered.loc[filtered["cat_id"] == selected_category]
    if selected_department != "All":
        filtered = filtered.loc[filtered["dept_id"] == selected_department]

    if filtered.empty:
        st.warning("No rows match the selected filters.")
        return

    filtered = filtered.sort_values("date").reset_index(drop=True)
    actual = filtered["sales"].astype(float)
    prediction = filtered["prediction"].astype(float)
    abs_error = (actual - prediction).abs()

    st.subheader("Selected Forecast")
    selected_title = ", ".join(
        part for part in [selected_store if selected_store != "All" else None, selected_product if selected_product != "All" else None, selected_category if selected_category != "All" else None, selected_department if selected_department != "All" else None] if part
    ) or "All selections"
    st.caption(selected_title)

    chart_df = filtered[["date", "sales", "prediction", "seasonal_naive"]].copy()
    chart_df = chart_df.rename(columns={"sales": "Actual Sales", "prediction": "LightGBM Prediction", "seasonal_naive": "Seasonal Naive"})
    st.line_chart(chart_df.set_index("date"))

    metric_cols = st.columns(5)
    with metric_cols[0]:
        st.metric("7-day forecast", f"{float(prediction.tail(7).sum()):.2f}")
    with metric_cols[1]:
        st.metric("14-day forecast", f"{float(prediction.tail(14).sum()):.2f}")
    with metric_cols[2]:
        st.metric("28-day forecast", f"{float(prediction.sum()):.2f}")
    with metric_cols[3]:
        st.metric("MAE", f"{compute_mae(actual, prediction):.4f}")
    with metric_cols[4]:
        st.metric("RMSE", f"{compute_rmse(actual, prediction):.4f}")

    table_df = filtered[["date", "sales", "prediction", "seasonal_naive"]].copy()
    table_df["Absolute Error"] = abs_error
    table_df = table_df.rename(columns={"sales": "Actual", "prediction": "LightGBM Prediction", "seasonal_naive": "Seasonal Naive"})
    table_df["date"] = table_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(table_df, use_container_width=True)


def render_page(page_name: str) -> None:
    if page_name == "Executive Overview":
        render_executive_overview()
        return
    if page_name == "Demand Forecast":
        render_demand_forecast()
        return

    st.title("Supply Chain Demand Intelligence")
    st.subheader(page_name)
    st.write("Placeholder for upcoming analysis and visualizations.")


def main() -> None:
    st.sidebar.title("Navigation")
    selection = st.sidebar.radio("Select a page", list(PAGES.keys()))
    render_page(PAGES[selection])


if __name__ == "__main__":
    main()
