"""
Unit tests for the scheduling engine.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from scheduler.scheduler import TaskScheduler, ScheduledTask
from scheduler.constraints import ScheduleConstraints, TimeWindow


@pytest.fixture
def basic_constraints():
    """Create basic constraints for testing."""
    return ScheduleConstraints(
        work_start=9 * 60,   # 9:00
        work_end=17 * 60,    # 17:00
    )


@pytest.fixture
def sample_tasks():
    """Create sample tasks for scheduling."""
    return pd.DataFrame([
        {"task_id": 1, "task_name": "High Priority Task", "task_category": "coding",
         "priority": 1, "deadline_urgency_hours": 4},
        {"task_id": 2, "task_name": "Medium Priority Task", "task_category": "writing",
         "priority": 3, "deadline_urgency_hours": 24},
        {"task_id": 3, "task_name": "Low Priority Task", "task_category": "research",
         "priority": 5, "deadline_urgency_hours": 48},
    ])


@pytest.fixture
def sample_durations():
    """Predicted durations for sample tasks."""
    return np.array([60, 45, 30])  # in minutes


class TestTimeWindow:
    """Tests for TimeWindow."""

    def test_overlap_detection(self):
        w1 = TimeWindow(9, 0, 10, 30)
        w2 = TimeWindow(10, 0, 11, 0)
        assert w1.overlaps(w2)

    def test_no_overlap(self):
        w1 = TimeWindow(9, 0, 10, 0)
        w2 = TimeWindow(10, 30, 11, 0)
        assert not w1.overlaps(w2)

    def test_contains_time(self):
        w = TimeWindow(12, 0, 13, 0)
        assert w.contains_time(12 * 60 + 30)  # 12:30
        assert not w.contains_time(13 * 60 + 5)  # 13:05

    def test_duration(self):
        w = TimeWindow(9, 0, 10, 30)
        assert w.duration_minutes == 90


class TestScheduleConstraints:
    """Tests for ScheduleConstraints."""

    def test_default_constraints(self):
        c = ScheduleConstraints()
        assert c.work_start == config.WORK_START_HOUR * 60
        assert c.work_end == config.WORK_END_HOUR * 60

    def test_blocked_window_check(self, basic_constraints):
        # Lunch time should be blocked
        assert not basic_constraints.is_time_available(12 * 60, 60)

    def test_available_slot(self, basic_constraints):
        assert basic_constraints.is_time_available(9 * 60, 60)

    def test_outside_work_hours(self, basic_constraints):
        assert not basic_constraints.is_time_available(7 * 60, 60)
        assert not basic_constraints.is_time_available(16 * 60, 120)

    def test_next_available_skips_blocked(self, basic_constraints):
        # Starting at noon should skip to after lunch
        next_slot = basic_constraints.next_available_time(12 * 60, 30)
        assert next_slot >= 13 * 60

    def test_add_custom_blocked_window(self, basic_constraints):
        basic_constraints.add_blocked_window(15, 0, 15, 30)
        assert not basic_constraints.is_time_available(15 * 60, 30)


class TestTaskScheduler:
    """Tests for the TaskScheduler."""

    def test_basic_scheduling(self, basic_constraints, sample_tasks, sample_durations):
        scheduler = TaskScheduler(basic_constraints)
        result = scheduler.schedule(sample_tasks, sample_durations)

        assert len(result) == 3
        scheduled = [t for t in result if t.is_scheduled]
        assert len(scheduled) == 3

    def test_priority_ordering(self, basic_constraints, sample_tasks, sample_durations):
        scheduler = TaskScheduler(basic_constraints)
        result = scheduler.schedule(sample_tasks, sample_durations)

        scheduled = sorted([t for t in result if t.is_scheduled], key=lambda t: t.start_time)
        # Highest priority (P1) should be scheduled first
        assert scheduled[0].priority <= scheduled[-1].priority

    def test_no_time_overlap(self, basic_constraints, sample_tasks, sample_durations):
        scheduler = TaskScheduler(basic_constraints)
        result = scheduler.schedule(sample_tasks, sample_durations)

        scheduled = sorted([t for t in result if t.is_scheduled], key=lambda t: t.start_time)
        for i in range(len(scheduled) - 1):
            assert scheduled[i].end_time <= scheduled[i + 1].start_time

    def test_overfilled_schedule(self, basic_constraints):
        """Test scheduling more tasks than time allows."""
        many_tasks = pd.DataFrame([
            {"task_id": i, "task_name": f"Task {i}", "task_category": "coding",
             "priority": 3, "deadline_urgency_hours": 24}
            for i in range(20)
        ])
        durations = np.array([60] * 20)  # 20 hours total — won't fit

        scheduler = TaskScheduler(basic_constraints)
        result = scheduler.schedule(many_tasks, durations)

        unscheduled = [t for t in result if not t.is_scheduled]
        assert len(unscheduled) > 0

    def test_empty_task_list(self, basic_constraints):
        scheduler = TaskScheduler(basic_constraints)
        result = scheduler.schedule(pd.DataFrame(columns=["task_id", "task_name", "task_category", "priority", "deadline_urgency_hours"]), np.array([]))
        assert len(result) == 0

    def test_schedule_summary(self, basic_constraints, sample_tasks, sample_durations):
        scheduler = TaskScheduler(basic_constraints)
        scheduler.schedule(sample_tasks, sample_durations)
        summary = scheduler.get_schedule_summary()

        assert "total_tasks" in summary
        assert "scheduled" in summary
        assert "utilization_percent" in summary
        assert summary["total_tasks"] == 3
