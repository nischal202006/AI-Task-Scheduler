"""
Feedback Collection Module for AI Task Scheduler.

Collects actual task durations from users and appends them to:
1. The main task history CSV (for model retraining)
2. The feedback log CSV (for prediction vs actual analysis)

The feedback loop is the key innovation — it enables the model
to improve over time based on real user data.
"""

import os
import sys
from datetime import datetime

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FeedbackCollector:
    """
    Collects and stores user feedback on task duration predictions.

    Maintains two data stores:
    1. task_history.csv — All task records (for retraining)
    2. feedback_log.csv — Prediction vs actual pairs (for analysis)
    """

    def __init__(self):
        self.history_path = config.TASK_HISTORY_FILE
        self.feedback_path = config.FEEDBACK_LOG_FILE
        self._ensure_files_exist()

    def _ensure_files_exist(self):
        """Create CSV files with headers if they don't exist."""
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)

        if not os.path.exists(self.feedback_path):
            feedback_df = pd.DataFrame(columns=[
                "timestamp",
                "task_id",
                "task_name",
                "task_category",
                "estimated_complexity",
                "predicted_duration",
                "actual_duration",
                "prediction_error",
                "absolute_error",
            ])
            feedback_df.to_csv(self.feedback_path, index=False)

    def record_feedback(
        self,
        task_data: dict,
        predicted_duration: float,
        actual_duration: float,
    ) -> dict:
        """
        Record user feedback for a completed task.

        Args:
            task_data: Dictionary with task features
            predicted_duration: ML model's prediction (minutes)
            actual_duration: User-reported actual time (minutes)

        Returns:
            Dictionary with feedback summary
        """
        # Calculate error metrics
        error = actual_duration - predicted_duration
        abs_error = abs(error)

        # Append to feedback log
        feedback_record = {
            "timestamp": datetime.now().isoformat(),
            "task_id": task_data.get("task_id", 0),
            "task_name": task_data.get("task_name", "Unknown"),
            "task_category": task_data.get("task_category", "unknown"),
            "estimated_complexity": task_data.get("estimated_complexity", 3),
            "predicted_duration": round(predicted_duration, 1),
            "actual_duration": round(actual_duration, 1),
            "prediction_error": round(error, 1),
            "absolute_error": round(abs_error, 1),
        }

        feedback_df = pd.DataFrame([feedback_record])
        feedback_df.to_csv(
            self.feedback_path, mode="a", header=False, index=False
        )

        # Append to task history (for retraining)
        task_record = {**task_data, "actual_duration_minutes": actual_duration}
        self._append_to_history(task_record)

        return {
            "predicted": predicted_duration,
            "actual": actual_duration,
            "error": error,
            "abs_error": abs_error,
            "accuracy_pct": round(max(0, 100 - (abs_error / max(actual_duration, 1) * 100)), 1),
        }

    def _append_to_history(self, task_record: dict):
        """Append a completed task record to the training history."""
        # Ensure all required columns are present
        record = {}
        for col in config.TASK_COLUMNS:
            record[col] = task_record.get(col, 0)

        record_df = pd.DataFrame([record])

        if os.path.exists(self.history_path):
            record_df.to_csv(
                self.history_path, mode="a", header=False, index=False
            )
        else:
            record_df.to_csv(self.history_path, index=False)

    def get_feedback_stats(self) -> dict:
        """
        Compute aggregate statistics from all feedback.

        Returns:
            Dictionary with MAE, accuracy, trend, and per-category stats
        """
        if not os.path.exists(self.feedback_path):
            return {"total_feedback": 0, "message": "No feedback collected yet"}

        df = pd.read_csv(self.feedback_path)
        if df.empty:
            return {"total_feedback": 0, "message": "No feedback collected yet"}

        stats = {
            "total_feedback": len(df),
            "overall_mae": round(df["absolute_error"].mean(), 1),
            "overall_accuracy_pct": round(
                max(0, 100 - (df["absolute_error"].mean() / df["actual_duration"].mean() * 100)), 1
            ),
            "avg_prediction": round(df["predicted_duration"].mean(), 1),
            "avg_actual": round(df["actual_duration"].mean(), 1),
        }

        # Per-category stats
        category_stats = {}
        for cat in df["task_category"].unique():
            cat_df = df[df["task_category"] == cat]
            category_stats[cat] = {
                "count": len(cat_df),
                "mae": round(cat_df["absolute_error"].mean(), 1),
                "avg_error": round(cat_df["prediction_error"].mean(), 1),
            }
        stats["category_stats"] = category_stats

        # Trend: compare first half vs second half MAE
        if len(df) >= 6:
            mid = len(df) // 2
            first_half_mae = df.iloc[:mid]["absolute_error"].mean()
            second_half_mae = df.iloc[mid:]["absolute_error"].mean()
            improvement = first_half_mae - second_half_mae
            stats["trend"] = {
                "first_half_mae": round(first_half_mae, 1),
                "second_half_mae": round(second_half_mae, 1),
                "improvement": round(improvement, 1),
                "improving": improvement > 0,
            }

        return stats

    def get_feedback_dataframe(self) -> pd.DataFrame:
        """Load and return the complete feedback log as a DataFrame."""
        if not os.path.exists(self.feedback_path):
            return pd.DataFrame()
        return pd.read_csv(self.feedback_path)

    def get_streak(self) -> int:
        """Get the current feedback streak (consecutive tasks with feedback)."""
        if not os.path.exists(self.feedback_path):
            return 0
        df = pd.read_csv(self.feedback_path)
        return len(df)


    def get_recent_feedback(self, n: int = 10) -> pd.DataFrame:
        """Get the N most recent feedback entries."""
        df = self.get_feedback_dataframe()
        if df.empty:
            return df
        return df.tail(n)
