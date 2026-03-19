"""
Prediction Analysis Module.

Standalone analysis of prediction vs actual performance.
Can be run independently or integrated into the Streamlit dashboard.
"""

import os
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def create_prediction_chart(feedback_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
    """
    Create a comprehensive prediction vs actual analysis chart.

    Args:
        feedback_df: DataFrame with predicted_duration and actual_duration columns
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Scatter Plot: Predicted vs Actual ---
    ax1 = axes[0]
    categories = feedback_df["task_category"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(categories), 1)))
    color_map = dict(zip(categories, colors))

    for cat in categories:
        cat_data = feedback_df[feedback_df["task_category"] == cat]
        ax1.scatter(
            cat_data["predicted_duration"],
            cat_data["actual_duration"],
            c=[color_map[cat]],
            label=cat,
            s=80,
            alpha=0.7,
            edgecolors="white",
            linewidth=0.5,
        )

    # Perfect prediction reference line
    max_val = max(
        feedback_df["predicted_duration"].max(),
        feedback_df["actual_duration"].max(),
    ) * 1.1
    ax1.plot([0, max_val], [0, max_val], "k--", alpha=0.4, label="Perfect prediction", linewidth=1.5)

    ax1.set_xlabel("Predicted Duration (min)", fontsize=12)
    ax1.set_ylabel("Actual Duration (min)", fontsize=12)
    ax1.set_title("Predicted vs Actual Duration", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- Error Over Time ---
    ax2 = axes[1]
    feedback_df = feedback_df.reset_index(drop=True)

    bar_colors = [color_map.get(cat, "gray") for cat in feedback_df["task_category"]]
    ax2.bar(range(len(feedback_df)), feedback_df["absolute_error"],
            color=bar_colors, alpha=0.7, edgecolor="white", linewidth=0.5)

    if len(feedback_df) >= 3:
        rolling_mae = feedback_df["absolute_error"].rolling(window=3, min_periods=1).mean()
        ax2.plot(range(len(rolling_mae)), rolling_mae, "r-", linewidth=2.5, label="Rolling MAE")
        ax2.legend(fontsize=10)

    ax2.set_xlabel("Task Number", fontsize=12)
    ax2.set_ylabel("Absolute Error (min)", fontsize=12)
    ax2.set_title("Prediction Error Over Time", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✓ Chart saved to {save_path}")

    return fig


def compute_analysis_metrics(feedback_df: pd.DataFrame) -> dict:
    """Compute comprehensive analysis metrics from feedback data."""
    if feedback_df.empty:
        return {"status": "no_data"}

    metrics = {
        "total_tasks": len(feedback_df),
        "overall_mae": round(feedback_df["absolute_error"].mean(), 1),
        "overall_rmse": round(np.sqrt((feedback_df["prediction_error"] ** 2).mean()), 1),
        "mean_predicted": round(feedback_df["predicted_duration"].mean(), 1),
        "mean_actual": round(feedback_df["actual_duration"].mean(), 1),
        "correlation": round(feedback_df["predicted_duration"].corr(feedback_df["actual_duration"]), 3),
    }

    # Per-category analysis
    category_analysis = {}
    for cat in feedback_df["task_category"].unique():
        cat_df = feedback_df[feedback_df["task_category"] == cat]
        category_analysis[cat] = {
            "count": len(cat_df),
            "mae": round(cat_df["absolute_error"].mean(), 1),
            "bias": round(cat_df["prediction_error"].mean(), 1),  # positive = under-predicting
        }
    metrics["per_category"] = category_analysis

    # Learning trend
    if len(feedback_df) >= 6:
        mid = len(feedback_df) // 2
        early_mae = feedback_df.iloc[:mid]["absolute_error"].mean()
        late_mae = feedback_df.iloc[mid:]["absolute_error"].mean()
        metrics["learning_trend"] = {
            "early_mae": round(early_mae, 1),
            "late_mae": round(late_mae, 1),
            "improvement_pct": round((early_mae - late_mae) / early_mae * 100, 1),
        }

    return metrics


if __name__ == "__main__":
    feedback_path = config.FEEDBACK_LOG_FILE
    if not os.path.exists(feedback_path):
        print("No feedback data found. Use the Streamlit app to collect feedback first.")
        sys.exit(0)

    df = pd.read_csv(feedback_path)
    if df.empty:
        print("Feedback log is empty. Complete some tasks first.")
        sys.exit(0)

    print("\nPrediction Analysis")
    print("=" * 50)

    metrics = compute_analysis_metrics(df)
    print(f"Total tasks analyzed: {metrics['total_tasks']}")
    print(f"Overall MAE: {metrics['overall_mae']} min")
    print(f"Correlation: {metrics['correlation']}")

    create_prediction_chart(df, save_path="prediction_analysis.png")
