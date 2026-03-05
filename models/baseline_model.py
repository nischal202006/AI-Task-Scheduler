"""
Baseline Prediction Model for AI Task Scheduler.

Predicts task duration using simple category-wise mean duration.
Serves as the benchmark against which the ML model is compared.
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class BaselineModel:
    """
    Baseline model that predicts task duration as the mean duration
    for each task category. Falls back to global mean for unseen categories.
    """

    def __init__(self):
        self.category_means = {}
        self.global_mean = 60.0  # Default fallback (1 hour)
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> "BaselineModel":
        """
        Compute mean duration per category from training data.

        Args:
            df: DataFrame with 'task_category' and 'actual_duration_minutes' columns
        """
        if df.empty:
            print("  ⚠ Warning: Empty training data, using global defaults")
            return self

        self.global_mean = df[config.TARGET_COLUMN].mean()
        self.category_means = (
            df.groupby("task_category")[config.TARGET_COLUMN]
            .mean()
            .to_dict()
        )
        self.is_fitted = True
        return self

    def predict(self, tasks: pd.DataFrame) -> np.ndarray:
        """
        Predict duration for each task based on its category.

        Args:
            tasks: DataFrame with 'task_category' column

        Returns:
            Array of predicted durations in minutes
        """
        predictions = tasks["task_category"].map(
            lambda cat: self.category_means.get(cat, self.global_mean)
        )
        return predictions.values

    def evaluate(self, df: pd.DataFrame) -> dict:
        """
        Evaluate model performance using MAE and RMSE.

        Args:
            df: DataFrame with features and actual durations

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(df)
        actual = df[config.TARGET_COLUMN].values

        mae = np.mean(np.abs(predictions - actual))
        rmse = np.sqrt(np.mean((predictions - actual) ** 2))
        mape = np.mean(np.abs((actual - predictions) / np.maximum(actual, 1))) * 100

        return {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape": round(mape, 2),
            "mean_predicted": round(np.mean(predictions), 2),
            "mean_actual": round(np.mean(actual), 2),
        }

    def get_category_stats(self) -> dict:
        """Return category-wise mean durations."""
        return {cat: round(mean, 1) for cat, mean in self.category_means.items()}


if __name__ == "__main__":
    # Quick test with existing data
    data_path = config.TASK_HISTORY_FILE
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        model = BaselineModel()
        model.fit(df)

        metrics = model.evaluate(df)
        print("\nBaseline Model — Training Set Evaluation")
        print(f"  MAE:  {metrics['mae']:.2f} minutes")
        print(f"  RMSE: {metrics['rmse']:.2f} minutes")
        print(f"  MAPE: {metrics['mape']:.1f}%")
        print(f"\nCategory means:")
        for cat, mean in model.get_category_stats().items():
            print(f"  {cat}: {mean} min")
    else:
        print(f"No data found at {data_path}. Run generate_data.py first.")
