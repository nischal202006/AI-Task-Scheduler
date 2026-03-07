"""
Random Forest ML Model for AI Task Scheduler.

Trains a Random Forest Regressor to predict task duration based on
task features. Includes the full pipeline: preprocessing → model → evaluation.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.model_utils import (
    build_preprocessor,
    prepare_features,
    split_data,
    evaluate_model,
    cross_validate,
    save_model,
    load_model,
)


class TaskDurationPredictor:
    """
    ML-based task duration predictor using Random Forest.

    Handles the complete lifecycle:
    - Training with feature preprocessing
    - Prediction for new tasks
    - Evaluation and cross-validation
    - Model persistence
    - Feature importance analysis
    """

    def __init__(self, params: dict = None):
        if params is None:
            params = config.RANDOM_FOREST_PARAMS

        self.pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("regressor", RandomForestRegressor(**params)),
        ])
        self.is_trained = False
        self.training_metrics = {}
        self.feature_importances_ = None

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """
        Train the model on the provided dataset.

        Args:
            df: Training DataFrame with feature and target columns
            verbose: Print training progress

        Returns:
            Dictionary with training and evaluation metrics
        """
        X_train, X_test, y_train, y_test = split_data(df)

        if verbose:
            print(f"  Training on {len(X_train)} samples, testing on {len(X_test)}...")

        # Fit the pipeline
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate on test set
        test_metrics = evaluate_model(self.pipeline, X_test, y_test)

        # Cross-validation
        X_full, y_full = prepare_features(df)
        cv_metrics = cross_validate(self.pipeline, X_full, y_full)

        # Extract feature importances
        self._extract_feature_importances(X_train)

        self.training_metrics = {
            "test": test_metrics,
            "cv": cv_metrics,
        }

        if verbose:
            print(f"  ✓ Test MAE:  {test_metrics['mae']:.2f} minutes")
            print(f"  ✓ Test RMSE: {test_metrics['rmse']:.2f} minutes")
            print(f"  ✓ Test R²:   {test_metrics['r2']:.4f}")
            print(f"  ✓ CV MAE:    {cv_metrics['cv_mae_mean']:.2f} ± {cv_metrics['cv_mae_std']:.2f}")

        return self.training_metrics

    def predict(self, tasks: pd.DataFrame) -> np.ndarray:
        """
        Predict duration for new tasks.

        Args:
            tasks: DataFrame with feature columns

        Returns:
            Array of predicted durations in minutes
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = tasks[config.FEATURE_COLUMNS]
        predictions = self.pipeline.predict(X)

        # Clamp predictions to reasonable range
        predictions = np.clip(predictions, 5, 480)

        return np.round(predictions, 1)

    def predict_single(self, task_dict: dict) -> float:
        """
        Predict duration for a single task.

        Args:
            task_dict: Dictionary with feature values

        Returns:
            Predicted duration in minutes
        """
        task_df = pd.DataFrame([task_dict])
        return self.predict(task_df)[0]

    def _extract_feature_importances(self, X_sample: pd.DataFrame):
        """Extract and map feature importances from the Random Forest."""
        regressor = self.pipeline.named_steps["regressor"]
        preprocessor = self.pipeline.named_steps["preprocessor"]

        # Get feature names after preprocessing
        try:
            feature_names = preprocessor.get_feature_names_out()
        except AttributeError:
            feature_names = [f"feature_{i}" for i in range(len(regressor.feature_importances_))]

        importances = regressor.feature_importances_
        self.feature_importances_ = dict(zip(feature_names, importances))

    def get_top_features(self, n: int = 10) -> list:
        """Get top N most important features."""
        if self.feature_importances_ is None:
            return []

        sorted_features = sorted(
            self.feature_importances_.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_features[:n]

    def explain_prediction(self, task_dict: dict) -> dict:
        """
        Provide a simple explanation for a prediction.

        Uses feature importances to highlight which factors most
        influenced the predicted duration.
        """
        prediction = self.predict_single(task_dict)
        top_features = self.get_top_features(5)

        explanation = {
            "predicted_minutes": prediction,
            "top_factors": [
                {"feature": name, "importance": round(imp * 100, 1)}
                for name, imp in top_features
            ],
            "category": task_dict.get("task_category", "unknown"),
            "complexity": task_dict.get("estimated_complexity", "unknown"),
        }
        return explanation

    def save(self, filepath: str = None) -> str:
        """Save the trained model pipeline to disk."""
        return save_model(self.pipeline, filepath)

    @classmethod
    def load(cls, filepath: str = None) -> "TaskDurationPredictor":
        """Load a trained model from disk."""
        predictor = cls.__new__(cls)
        predictor.pipeline = load_model(filepath)
        predictor.is_trained = True
        predictor.training_metrics = {}
        predictor.feature_importances_ = None
        return predictor


if __name__ == "__main__":
    data_path = config.TASK_HISTORY_FILE
    if not os.path.exists(data_path):
        print(f"No data found at {data_path}. Run generate_data.py first.")
        sys.exit(1)

    print("=" * 60)
    print("Training Task Duration Predictor (Random Forest)")
    print("=" * 60)

    df = pd.read_csv(data_path)
    print(f"\nDataset: {len(df)} records")

    predictor = TaskDurationPredictor()
    metrics = predictor.train(df)

    print(f"\nTop 10 Important Features:")
    for name, importance in predictor.get_top_features(10):
        bar = "█" * int(importance * 50)
        print(f"  {name:35s} {importance:.3f}  {bar}")

    # Save model
    predictor.save()

    # Example prediction
    sample_task = {
        "task_category": "coding",
        "estimated_complexity": 4,
        "day_of_week": "Wednesday",
        "time_of_day": "morning",
        "deadline_urgency_hours": 24.0,
        "task_word_count": 10,
        "historical_avg_similar": 85.0,
    }
    explanation = predictor.explain_prediction(sample_task)
    print(f"\nSample prediction: {explanation['predicted_minutes']:.1f} minutes")
    print(f"  Category: {explanation['category']}, Complexity: {explanation['complexity']}")
    for factor in explanation["top_factors"]:
        print(f"  {factor['feature']}: {factor['importance']}%")
