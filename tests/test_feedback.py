"""
Unit tests for the feedback collection and retraining pipeline.
"""

import os
import sys
import tempfile
import shutil
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from feedback.feedback_collector import FeedbackCollector
from feedback.retrain import RetrainingPipeline
from data.generate_data import generate_dataset


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory and patch config paths."""
    original_history = config.TASK_HISTORY_FILE
    original_feedback = config.FEEDBACK_LOG_FILE
    original_model = config.TRAINED_MODEL_FILE

    config.TASK_HISTORY_FILE = str(tmp_path / "task_history.csv")
    config.FEEDBACK_LOG_FILE = str(tmp_path / "feedback_log.csv")
    config.TRAINED_MODEL_FILE = str(tmp_path / "trained_model.pkl")

    yield tmp_path

    config.TASK_HISTORY_FILE = original_history
    config.FEEDBACK_LOG_FILE = original_feedback
    config.TRAINED_MODEL_FILE = original_model


class TestFeedbackCollector:
    """Tests for FeedbackCollector."""

    def test_record_feedback(self, temp_data_dir):
        collector = FeedbackCollector()
        task_data = {
            "task_id": 1,
            "task_name": "Test task",
            "task_category": "coding",
            "estimated_complexity": 3,
        }
        result = collector.record_feedback(task_data, predicted_duration=60.0, actual_duration=75.0)

        assert result["predicted"] == 60.0
        assert result["actual"] == 75.0
        assert result["error"] == 15.0
        assert result["abs_error"] == 15.0

    def test_feedback_stats(self, temp_data_dir):
        collector = FeedbackCollector()

        # Record multiple feedback entries
        for i in range(5):
            task_data = {
                "task_id": i + 1,
                "task_name": f"Task {i}",
                "task_category": "coding",
                "estimated_complexity": 3,
            }
            collector.record_feedback(task_data, 60.0 + i * 5, 65.0 + i * 3)

        stats = collector.get_feedback_stats()
        assert stats["total_feedback"] == 5
        assert stats["overall_mae"] >= 0

    def test_streak_counter(self, temp_data_dir):
        collector = FeedbackCollector()
        assert collector.get_streak() == 0

        task_data = {"task_id": 1, "task_name": "Task", "task_category": "coding", "estimated_complexity": 3}
        collector.record_feedback(task_data, 60, 65)
        assert collector.get_streak() == 1

    def test_empty_stats(self, temp_data_dir):
        collector = FeedbackCollector()
        stats = collector.get_feedback_stats()
        assert stats["total_feedback"] == 0


class TestRetrainingPipeline:
    """Tests for RetrainingPipeline."""

    def test_cold_start_phase(self, temp_data_dir):
        pipeline = RetrainingPipeline()
        pipeline.initialize()
        assert pipeline.get_prediction_phase() == "cold_start"

    def test_cold_start_predictions(self, temp_data_dir):
        pipeline = RetrainingPipeline()
        pipeline.initialize()

        tasks = pd.DataFrame([
            {"task_category": "coding", "estimated_complexity": 3,
             "day_of_week": "Monday", "time_of_day": "morning",
             "deadline_urgency_hours": 24, "task_word_count": 10,
             "historical_avg_similar": 0},
        ])
        predictions = pipeline.predict(tasks)
        assert len(predictions) == 1
        assert predictions[0] > 0

    def test_transition_phase(self, temp_data_dir):
        # Generate enough data for transition
        df = generate_dataset(15)
        df.to_csv(config.TASK_HISTORY_FILE, index=False)

        pipeline = RetrainingPipeline()
        pipeline.initialize(df)
        assert pipeline.get_prediction_phase() == "transition"
        assert 0 < pipeline.get_blending_alpha() < 1

    def test_personalized_phase(self, temp_data_dir):
        df = generate_dataset(30)
        df.to_csv(config.TASK_HISTORY_FILE, index=False)

        pipeline = RetrainingPipeline()
        pipeline.initialize(df)
        assert pipeline.get_prediction_phase() == "personalized"
        assert pipeline.get_blending_alpha() == 1.0

    def test_retrain_cold_start_skips(self, temp_data_dir):
        df = generate_dataset(5)
        df.to_csv(config.TASK_HISTORY_FILE, index=False)

        pipeline = RetrainingPipeline()
        pipeline.initialize(df)
        result = pipeline.retrain()
        assert result["status"] == "skipped"

    def test_retrain_success(self, temp_data_dir):
        df = generate_dataset(30)
        df.to_csv(config.TASK_HISTORY_FILE, index=False)

        pipeline = RetrainingPipeline()
        pipeline.initialize(df)
        result = pipeline.retrain()
        assert result["status"] == "success"
        assert "metrics" in result
