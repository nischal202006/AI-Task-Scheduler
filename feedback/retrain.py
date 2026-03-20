"""
Model Retraining Pipeline for AI Task Scheduler.

Handles:
1. Retraining the ML model with new feedback data
2. Cold start detection and global fallback
3. Personalization transition (global → personal predictions)
4. Model versioning with timestamps
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.ml_model import TaskDurationPredictor
from models.baseline_model import BaselineModel
from models.model_utils import save_model


class RetrainingPipeline:
    """
    Manages the model retraining lifecycle.

    Handles three phases of prediction:
    - Cold Start (< 10 tasks): Use global averages
    - Transition (10-25 tasks): Blend global + personal predictions
    - Full Personal (25+ tasks): Use fully personalized model
    """

    def __init__(self):
        self.predictor = None
        self.baseline = BaselineModel()
        self.global_averages = {}
        self.task_count = 0

    def get_prediction_phase(self) -> str:
        """Determine current prediction phase based on data volume."""
        if self.task_count < config.COLD_START_THRESHOLD:
            return "cold_start"
        elif self.task_count < config.FULL_PERSONAL_THRESHOLD:
            return "transition"
        else:
            return "personalized"

    def get_blending_alpha(self) -> float:
        """
        Calculate blending factor for transition phase.

        Alpha ranges from 0 (fully global) to 1 (fully personal).
        Linearly interpolates based on task count between thresholds.
        """
        if self.task_count <= config.COLD_START_THRESHOLD:
            return config.BLENDING_ALPHA_MIN

        if self.task_count >= config.FULL_PERSONAL_THRESHOLD:
            return config.BLENDING_ALPHA_MAX

        # Linear interpolation
        progress = (self.task_count - config.COLD_START_THRESHOLD) / (
            config.FULL_PERSONAL_THRESHOLD - config.COLD_START_THRESHOLD
        )
        return config.BLENDING_ALPHA_MIN + progress * (
            config.BLENDING_ALPHA_MAX - config.BLENDING_ALPHA_MIN
        )

    def initialize(self, df: pd.DataFrame = None):
        """
        Initialize the pipeline with existing data.

        Loads data, computes global averages, and trains models as appropriate.
        """
        if df is None:
            if os.path.exists(config.TASK_HISTORY_FILE):
                df = pd.read_csv(config.TASK_HISTORY_FILE)
            else:
                df = pd.DataFrame()

        self.task_count = len(df)

        if df is None or df.empty:
            # Pure cold start — use hardcoded defaults
            self.global_averages = {
                "coding": 90, "writing": 60, "research": 75,
                "meeting": 45, "design": 70, "study": 55,
            }
            return

        # Compute global averages
        self.global_averages = (
            df.groupby("task_category")[config.TARGET_COLUMN]
            .mean()
            .to_dict()
        )

        # Train baseline
        self.baseline.fit(df)

        # Train ML model if enough data
        phase = self.get_prediction_phase()
        if phase in ("transition", "personalized"):
            self.predictor = TaskDurationPredictor()
            self.predictor.train(df, verbose=False)

    def predict(self, task_data: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions based on current phase.

        Cold Start: Returns global category averages
        Transition: Blends global + personal predictions
        Personal: Returns ML model predictions
        """
        phase = self.get_prediction_phase()

        if phase == "cold_start":
            # Use global averages
            predictions = task_data["task_category"].map(
                lambda cat: self.global_averages.get(cat, 60.0)
            ).values
            return predictions

        elif phase == "transition":
            alpha = self.get_blending_alpha()
            global_pred = task_data["task_category"].map(
                lambda cat: self.global_averages.get(cat, 60.0)
            ).values

            if self.predictor and self.predictor.is_trained:
                personal_pred = self.predictor.predict(task_data)
                blended = alpha * personal_pred + (1 - alpha) * global_pred
                return blended
            else:
                return global_pred

        else:  # personalized
            if self.predictor and self.predictor.is_trained:
                return self.predictor.predict(task_data)
            else:
                return self.baseline.predict(task_data)

    def retrain(self, force: bool = False) -> dict:
        """
        Retrain the ML model with current data.

        Args:
            force: Force retraining even in cold start phase

        Returns:
            Dictionary with retraining results
        """
        if not os.path.exists(config.TASK_HISTORY_FILE):
            return {"status": "error", "message": "No training data available"}

        df = pd.read_csv(config.TASK_HISTORY_FILE)
        self.task_count = len(df)
        phase = self.get_prediction_phase()

        if phase == "cold_start" and not force:
            return {
                "status": "skipped",
                "message": f"Only {self.task_count} tasks — need {config.COLD_START_THRESHOLD} for ML training",
                "phase": phase,
                "task_count": self.task_count,
            }

        # Update global averages
        self.global_averages = (
            df.groupby("task_category")[config.TARGET_COLUMN]
            .mean()
            .to_dict()
        )
        self.baseline.fit(df)

        # Train ML model
        self.predictor = TaskDurationPredictor()
        metrics = self.predictor.train(df, verbose=True)

        # Save model with version
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_path = f"models/model_v{timestamp}.pkl"
        self.predictor.save()
        self.predictor.save(version_path)

        return {
            "status": "success",
            "phase": phase,
            "task_count": self.task_count,
            "alpha": self.get_blending_alpha(),
            "metrics": metrics,
            "model_path": version_path,
        }

    def get_status(self) -> dict:
        """Get current pipeline status."""
        phase = self.get_prediction_phase()
        return {
            "phase": phase,
            "task_count": self.task_count,
            "cold_start_threshold": config.COLD_START_THRESHOLD,
            "full_personal_threshold": config.FULL_PERSONAL_THRESHOLD,
            "blending_alpha": self.get_blending_alpha(),
            "model_trained": self.predictor is not None and self.predictor.is_trained,
            "progress_to_personal": min(100, round(
                self.task_count / config.FULL_PERSONAL_THRESHOLD * 100, 1
            )),
        }
