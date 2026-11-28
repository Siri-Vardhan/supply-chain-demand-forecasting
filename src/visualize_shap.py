"""Create presentation-ready SHAP visualizations from persisted SHAP artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

EVALUATION_DIR = Path("data/processed/evaluation")
SHAP_VALUES_PATH = EVALUATION_DIR / "shap_values.parquet"
IMPORTANCE_PATH = EVALUATION_DIR / "shap_feature_importance.csv"
LOCAL_PATH = EVALUATION_DIR / "shap_sample_explanations.csv"
GLOBAL_PNG_PATH = EVALUATION_DIR / "shap_feature_importance.png"
BEESWARM_PNG_PATH = EVALUATION_DIR / "shap_beeswarm.png"
LOCAL_PNG_PATH = EVALUATION_DIR / "shap_local_explanation.png"


def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the persisted SHAP values, feature importance, and local explanations."""
    shap_values = pd.read_parquet(SHAP_VALUES_PATH)
    importance = pd.read_csv(IMPORTANCE_PATH)
    local = pd.read_csv(LOCAL_PATH)
    return shap_values, importance, local


def validate_visualization_inputs(
    shap_values: pd.DataFrame,
    importance: pd.DataFrame,
    local: pd.DataFrame,
) -> None:
    """Validate that the existing SHAP artifacts are ready for plotting."""
    if shap_values.empty:
        raise ValueError("SHAP value artifact is empty.")
    if importance.empty:
        raise ValueError("SHAP importance artifact is empty.")
    if local.empty:
        raise ValueError("Local explanation artifact is empty.")
    required_importance = {"feature", "mean_absolute_shap", "rank"}
    required_local = {"item_id", "store_id", "date", "prediction", "top_1_feature", "top_1_shap", "top_2_feature", "top_2_shap", "top_3_feature", "top_3_shap"}
    if not required_importance.issubset(importance.columns):
        raise KeyError("Importance CSV is missing required columns.")
    if not required_local.issubset(local.columns):
        raise KeyError("Local explanation CSV is missing required columns.")
    if (importance["mean_absolute_shap"] < 0).any():
        raise ValueError("Importance values must be non-negative.")
    if shap_values.shape[1] != len(importance):
        raise ValueError("SHAP feature count does not match the number of importance rows.")


def plot_global_importance(importance: pd.DataFrame) -> None:
    """Create the global feature importance horizontal bar plot."""
    top_15 = importance.head(15).sort_values("mean_absolute_shap", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top_15["feature"], top_15["mean_absolute_shap"])
    ax.invert_yaxis()
    ax.set_title("LightGBM SHAP Feature Importance")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(GLOBAL_PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_beeswarm(shap_values: pd.DataFrame, importance: pd.DataFrame) -> None:
    """Create a SHAP beeswarm summary using the persisted SHAP values."""
    top_15_features = importance.head(15)["feature"].tolist()
    shap_values_for_plot = shap_values.loc[:, top_15_features]
    shap_values_array = shap_values_for_plot.to_numpy(dtype=float)
    shap_summary = shap.Explanation(
        values=shap_values_array,
        data=shap_values_for_plot.to_numpy(dtype=float),
        feature_names=top_15_features,
    )
    shap.plots.beeswarm(shap_summary, max_display=15, show=False)
    plt.gcf().set_size_inches(10, 8)
    plt.gcf().savefig(BEESWARM_PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close()


def plot_local_explanation(local: pd.DataFrame) -> None:
    """Create a local explanation plot for one representative sampled row."""
    row = local.iloc[0].copy()
    features = [
        "top_1_feature",
        "top_2_feature",
        "top_3_feature",
    ]
    values = [
        row["top_1_shap"],
        row["top_2_shap"],
        row["top_3_shap"],
    ]
    labels = [row["top_1_feature"], row["top_2_feature"], row["top_3_feature"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, values)
    ax.set_title(f"Local SHAP Explanation: {row['item_id']} / {row['store_id']} / {row['date']}")
    ax.set_xlabel("SHAP value")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(LOCAL_PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def validate_outputs() -> tuple[bool, str, str, str]:
    """Validate that the plotting output files exist and are non-empty."""
    files = [GLOBAL_PNG_PATH, BEESWARM_PNG_PATH, LOCAL_PNG_PATH]
    for path in files:
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected non-empty visualization not found: {path}")
    return True, str(GLOBAL_PNG_PATH), str(BEESWARM_PNG_PATH), str(LOCAL_PNG_PATH)


def main() -> None:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    shap_values, importance, local = load_artifacts()
    validate_visualization_inputs(shap_values, importance, local)

    plot_global_importance(importance)
    plot_beeswarm(shap_values, importance)
    plot_local_explanation(local)

    ok, global_path, beeswarm_path, local_path = validate_outputs()
    if not ok:
        raise RuntimeError("Visualization validation failed.")

    print("global_path=", global_path)
    print("beeswarm_path=", beeswarm_path)
    print("local_path=", local_path)
    print("selected_item_id=", local.iloc[0]["item_id"])
    print("selected_store_id=", local.iloc[0]["store_id"])
    print("selected_date=", local.iloc[0]["date"])
    print("top_5_features=", importance.head(5).to_dict(orient="records"))
    print("validation_status=PASS")


if __name__ == "__main__":
    main()
