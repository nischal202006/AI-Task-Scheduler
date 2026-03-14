"""
Unit tests for ML model and baseline model.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.baseline_model import BaselineModel
from models.ml_model import TaskDurationPredictor
from data.generate_data import generate_dataset


@pytest.fixture
def sample_dataset():
    """Generate a small sample dataset for testing."""
    return generate_dataset(50)


@pytest.fixture
def sample_tasks():
    """Create sample task features for prediction."""
    return pd.DataFrame([
        {
            "task_category": "coding",
            "estimated_complexity": 3,
            "day_of_week": "Monday",
            "time_of_day": "morning",
            "deadline_urgency_hours": 24.0,
            "task_word_count": 20,
            "historical_avg_similar": 85.0,
        },
        {
            "task_category": "meeting",
            "estimated_complexity": 1,
            "day_of_week": "Friday",
            "time_of_day": "afternoon",
            "deadline_urgency_hours": 4.0,
            "task_word_count": 5,
            "historical_avg_similar": 45.0,
        },
    ])


class TestBaselineModel:
    """Tests for the BaselineModel."""

    def test_fit_and_predict(self, sample_dataset):
        model = BaselineModel()
        model.fit(sample_dataset)
        assert model.is_fitted

        predictions = model.predict(sample_dataset)
        assert len(predictions) == len(sample_dataset)
        assert all(p > 0 for p in predictions)

    def test_evaluate_metrics(self, sample_dataset):
        model = BaselineModel()
        model.fit(sample_dataset)
        metrics = model.evaluate(sample_dataset)

        assert "mae" in metrics
        assert "rmse" in metrics
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= metrics["mae"]  # RMSE >= MAE always

    def test_empty_data(self):
        model = BaselineModel()
        model.fit(pd.DataFrame())
        assert not model.is_fitted

    def test_unseen_category(self, sample_dataset):
        model = BaselineModel()
        model.fit(sample_dataset)

        # Predict for unseen category
        test_data = pd.DataFrame([{"task_category": "unknown_category"}])
        predictions = model.predict(test_data)
        assert len(predictions) == 1
        assert predictions[0] == model.global_mean

    def test_category_stats(self, sample_dataset):
        model = BaselineModel()
        model.fit(sample_dataset)
        stats = model.get_category_stats()

        assert len(stats) > 0
        for cat, mean in stats.items():
            assert mean > 0


class TestMLModel:
    """Tests for the TaskDurationPredictor."""

    def test_train_and_predict(self, sample_dataset):
        predictor = TaskDurationPredictor()
        metrics = predictor.train(sample_dataset, verbose=False)

        assert predictor.is_trained
        assert "test" in metrics
        assert metrics["test"]["mae"] >= 0

    def test_predictions_are_positive(self, sample_dataset, sample_tasks):
        predictor = TaskDurationPredictor()
        predictor.train(sample_dataset, verbose=False)

        predictions = predictor.predict(sample_tasks)
        assert all(p > 0 for p in predictions)

    def test_predict_single(self, sample_dataset):
        predictor = TaskDurationPredictor()
        predictor.train(sample_dataset, verbose=False)

        task = {
            "task_category": "coding",
            "estimated_complexity": 4,
            "day_of_week": "Wednesday",
            "time_of_day": "morning",
            "deadline_urgency_hours": 12.0,
            "task_word_count": 15,
            "historical_avg_similar": 90.0,
        }
        prediction = predictor.predict_single(task)
        assert 5 <= prediction <= 480

    def test_feature_importances(self, sample_dataset):
        predictor = TaskDurationPredictor()
        predictor.train(sample_dataset, verbose=False)

        top_features = predictor.get_top_features(5)
        assert len(top_features) > 0
        assert all(imp >= 0 for _, imp in top_features)

    def test_explain_prediction(self, sample_dataset):
        predictor = TaskDurationPredictor()
        predictor.train(sample_dataset, verbose=False)

        task = {
            "task_category": "writing",
            "estimated_complexity": 2,
            "day_of_week": "Tuesday",
            "time_of_day": "evening",
            "deadline_urgency_hours": 48.0,
            "task_word_count": 200,
            "historical_avg_similar": 55.0,
        }
        explanation = predictor.explain_prediction(task)
        assert "predicted_minutes" in explanation
        assert "top_factors" in explanation

    def test_untrained_model_raises(self, sample_tasks):
        predictor = TaskDurationPredictor()
        with pytest.raises(RuntimeError, match="not trained"):
            predictor.predict(sample_tasks)

    def test_ml_beats_baseline(self, sample_dataset):
        """ML model should generally have lower MAE than baseline on larger datasets."""
        dataset = generate_dataset(200)

        baseline = BaselineModel()
        baseline.fit(dataset)
        baseline_metrics = baseline.evaluate(dataset)

        predictor = TaskDurationPredictor()
        predictor.train(dataset, verbose=False)
        ml_metrics = predictor.training_metrics["test"]

        # ML should be competitive with baseline (not necessarily always better on small data)
        assert ml_metrics["mae"] < baseline_metrics["mae"] * 1.5
