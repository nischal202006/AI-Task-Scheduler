"""
Core Scheduling Engine for AI Task Scheduler.

Implements a priority-based scheduling algorithm that:
1. Sorts tasks by priority and deadline urgency
2. Allocates time slots respecting constraints
3. Handles blocked windows and break requirements
4. Detects and resolves scheduling conflicts
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import sys
import os

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from scheduler.constraints import ScheduleConstraints, TimeWindow


@dataclass
class ScheduledTask:
    """A task with its assigned time slot."""
    task_id: int
    task_name: str
    task_category: str
    priority: int
    predicted_duration: float
    start_time: int          # Minutes from midnight
    end_time: int            # Minutes from midnight
    deadline_urgency_hours: float
    is_scheduled: bool = True
    conflict_reason: str = ""

    @property
    def start_formatted(self) -> str:
        """Format start time as HH:MM."""
        return f"{self.start_time // 60:02d}:{self.start_time % 60:02d}"

    @property
    def end_formatted(self) -> str:
        """Format end time as HH:MM."""
        return f"{self.end_time // 60:02d}:{self.end_time % 60:02d}"

    @property
    def duration_minutes(self) -> float:
        return self.end_time - self.start_time

    def __repr__(self) -> str:
        status = "✓" if self.is_scheduled else "✗"
        return (
            f"[{status}] {self.start_formatted}-{self.end_formatted} | "
            f"P{self.priority} | {self.task_name} ({self.task_category}) | "
            f"{self.predicted_duration:.0f}min"
        )


class TaskScheduler:
    """
    Priority-based task scheduler with constraint support.

    Scheduling Algorithm:
    1. Sort tasks by: priority (ascending) → deadline urgency (ascending)
    2. For each task, find the earliest available time slot
    3. Check constraints (blocked windows, consecutive hours)
    4. Insert mandatory breaks when max consecutive hours reached
    5. Mark unschedulable tasks with conflict reasons
    """

    def __init__(self, constraints: ScheduleConstraints = None):
        self.constraints = constraints or ScheduleConstraints()
        self.scheduled_tasks: List[ScheduledTask] = []
        self.unscheduled_tasks: List[ScheduledTask] = []
        self.consecutive_work_minutes = 0

    def schedule(
        self,
        tasks: pd.DataFrame,
        predicted_durations: np.ndarray,
    ) -> List[ScheduledTask]:
        """
        Schedule all tasks into available time slots.

        Args:
            tasks: DataFrame with task details (task_name, priority, etc.)
            predicted_durations: Array of predicted durations in minutes

        Returns:
            List of ScheduledTask objects (both scheduled and unscheduled)
        """
        self.scheduled_tasks = []
        self.unscheduled_tasks = []
        self.consecutive_work_minutes = 0

        if tasks.empty:
            return []

        # Create task list with predicted durations
        task_list = self._prepare_tasks(tasks, predicted_durations)

        # Sort by priority (1=highest), then by deadline urgency (ascending)
        task_list.sort(key=lambda t: (t["priority"], t["deadline_urgency_hours"]))

        current_time = self.constraints.work_start

        for task in task_list:
            duration = int(np.ceil(task["predicted_duration"]))

            # Check if break is needed
            if self.consecutive_work_minutes >= self.constraints.max_consecutive_minutes:
                current_time += self.constraints.break_duration
                self.consecutive_work_minutes = 0

            # Find next available slot
            slot_start = self.constraints.next_available_time(current_time, duration)

            if slot_start == -1:
                # Cannot schedule today
                scheduled = ScheduledTask(
                    task_id=task["task_id"],
                    task_name=task["task_name"],
                    task_category=task["task_category"],
                    priority=task["priority"],
                    predicted_duration=task["predicted_duration"],
                    start_time=0,
                    end_time=0,
                    deadline_urgency_hours=task["deadline_urgency_hours"],
                    is_scheduled=False,
                    conflict_reason="No available time slot today",
                )
                self.unscheduled_tasks.append(scheduled)
            else:
                # Check if we skipped time (implies a break happened)
                if slot_start > current_time + self.constraints.break_duration:
                    self.consecutive_work_minutes = 0

                scheduled = ScheduledTask(
                    task_id=task["task_id"],
                    task_name=task["task_name"],
                    task_category=task["task_category"],
                    priority=task["priority"],
                    predicted_duration=task["predicted_duration"],
                    start_time=slot_start,
                    end_time=slot_start + duration,
                    deadline_urgency_hours=task["deadline_urgency_hours"],
                )
                self.scheduled_tasks.append(scheduled)
                self.consecutive_work_minutes += duration
                current_time = slot_start + duration

        all_tasks = self.scheduled_tasks + self.unscheduled_tasks
        return all_tasks

    def _prepare_tasks(self, df: pd.DataFrame, durations: np.ndarray) -> list:
        """Convert DataFrame rows + durations into task dictionaries."""
        tasks = []
        for i, (_, row) in enumerate(df.iterrows()):
            tasks.append({
                "task_id": row.get("task_id", i + 1),
                "task_name": row.get("task_name", f"Task {i + 1}"),
                "task_category": row["task_category"],
                "priority": row["priority"],
                "deadline_urgency_hours": row.get("deadline_urgency_hours", 24),
                "predicted_duration": durations[i],
            })
        return tasks

    def detect_conflicts(self) -> list:
        """Detect any overlapping tasks in the current schedule."""
        conflicts = []
        sorted_tasks = sorted(self.scheduled_tasks, key=lambda t: t.start_time)
        for i in range(len(sorted_tasks) - 1):
            if sorted_tasks[i].end_time > sorted_tasks[i + 1].start_time:
                conflicts.append((sorted_tasks[i], sorted_tasks[i + 1]))
        return conflicts

    def get_schedule_summary(self) -> dict:
        """Get a summary of the current schedule."""
        total = len(self.scheduled_tasks) + len(self.unscheduled_tasks)
        scheduled = len(self.scheduled_tasks)

        total_duration = sum(t.duration_minutes for t in self.scheduled_tasks)

        # Calculate utilization
        available_minutes = self.constraints.work_end - self.constraints.work_start
        blocked_minutes = sum(
            w.duration_minutes for w in self.constraints.blocked_windows
        )
        effective_minutes = available_minutes - blocked_minutes
        utilization = (total_duration / effective_minutes * 100) if effective_minutes > 0 else 0

        return {
            "total_tasks": total,
            "scheduled": scheduled,
            "unscheduled": total - scheduled,
            "total_duration_minutes": round(total_duration, 0),
            "utilization_percent": round(utilization, 1),
            "work_window": f"{self.constraints.work_start // 60:02d}:00 - {self.constraints.work_end // 60:02d}:00",
        }

    def add_blocked_window(self, start_h: int, start_m: int, end_h: int, end_m: int):
        """Add a custom blocked time window to the schedule."""
        self.constraints.add_blocked_window(start_h, start_m, end_h, end_m)

    def print_schedule(self):
        """Print a formatted schedule to console."""
        print("\n" + "=" * 70)
        print("TASK SCHEDULE")
        print("=" * 70)

        if self.scheduled_tasks:
            print("\nScheduled Tasks:")
            for task in sorted(self.scheduled_tasks, key=lambda t: t.start_time):
                print(f"  {task}")

        if self.unscheduled_tasks:
            print("\nUnscheduled Tasks:")
            for task in self.unscheduled_tasks:
                print(f"  {task} — Reason: {task.conflict_reason}")

        summary = self.get_schedule_summary()
        print(f"\nSummary: {summary['scheduled']}/{summary['total_tasks']} tasks scheduled")
        print(f"Total work: {summary['total_duration_minutes']:.0f} min | Utilization: {summary['utilization_percent']}%")
        print("=" * 70)
