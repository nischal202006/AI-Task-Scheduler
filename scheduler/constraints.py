"""
Scheduling Constraints for AI Task Scheduler.

Defines constraint types and validation logic for the scheduling engine.
Supports:
- Blocked time windows (lunch breaks, meetings, etc.)
- Maximum consecutive work hours before mandatory break
- Work hour boundaries (start/end of day)
"""

from dataclasses import dataclass
from typing import List, Tuple

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class TimeWindow:
    """Represents a time window with start and end hours/minutes."""
    start_hour: int
    start_minute: int
    end_hour: int
    end_minute: int

    @property
    def start_minutes(self) -> int:
        """Convert start time to minutes from midnight."""
        return self.start_hour * 60 + self.start_minute

    @property
    def end_minutes(self) -> int:
        """Convert end time to minutes from midnight."""
        return self.end_hour * 60 + self.end_minute

    @property
    def duration_minutes(self) -> int:
        """Duration of the window in minutes."""
        return self.end_minutes - self.start_minutes

    def overlaps(self, other: "TimeWindow") -> bool:
        """Check if this window overlaps with another."""
        return self.start_minutes < other.end_minutes and other.start_minutes < self.end_minutes

    def contains_time(self, time_minutes: int) -> bool:
        """Check if a given time (in minutes from midnight) falls within this window."""
        return self.start_minutes <= time_minutes < self.end_minutes

    def __repr__(self) -> str:
        return f"{self.start_hour:02d}:{self.start_minute:02d}-{self.end_hour:02d}:{self.end_minute:02d}"


@dataclass
class ScheduleConstraints:
    """
    Collection of all scheduling constraints.

    Attributes:
        work_start: Earliest start time (minutes from midnight)
        work_end: Latest end time (minutes from midnight)
        blocked_windows: List of blocked time windows
        max_consecutive_minutes: Maximum consecutive work minutes
        break_duration: Mandatory break duration in minutes
    """
    work_start: int = config.WORK_START_HOUR * 60
    work_end: int = config.WORK_END_HOUR * 60
    blocked_windows: List[TimeWindow] = None
    max_consecutive_minutes: int = int(config.MAX_CONSECUTIVE_HOURS * 60)
    break_duration: int = config.BREAK_DURATION_MINUTES

    def __post_init__(self):
        if self.blocked_windows is None:
            self.blocked_windows = [
                TimeWindow(*w) for w in config.DEFAULT_BLOCKED_WINDOWS
            ]

    def is_time_available(self, start_min: int, duration_min: int) -> bool:
        """
        Check if a time slot is available (not blocked and within work hours).

        Args:
            start_min: Start time in minutes from midnight
            duration_min: Duration in minutes

        Returns:
            True if the entire slot is available
        """
        end_min = start_min + duration_min

        # Check work hour boundaries
        if start_min < self.work_start or end_min > self.work_end:
            return False

        # Check blocked windows
        task_window = TimeWindow(
            start_min // 60, start_min % 60,
            end_min // 60, end_min % 60,
        )
        for blocked in self.blocked_windows:
            if task_window.overlaps(blocked):
                return False

        return True

    def next_available_time(self, current_min: int, duration_min: int) -> int:
        """
        Find the next available time slot that can fit the given duration.

        Args:
            current_min: Current time in minutes from midnight
            duration_min: Required duration in minutes

        Returns:
            Start time of the next available slot (minutes from midnight),
            or -1 if no slot is available today
        """
        time = max(current_min, self.work_start)

        while time + duration_min <= self.work_end:
            if self.is_time_available(time, duration_min):
                return time

            # Skip past any blocked window
            skipped = False
            for blocked in self.blocked_windows:
                if blocked.contains_time(time):
                    time = blocked.end_minutes
                    skipped = True
                    break

            if not skipped:
                time += config.SLOT_DURATION_MINUTES

        return -1  # No slot available today

    def add_blocked_window(self, start_hour: int, start_min: int,
                           end_hour: int, end_min: int):
        """Add a custom blocked window."""
        window = TimeWindow(start_hour, start_min, end_hour, end_min)
        self.blocked_windows.append(window)
        # Sort by start time
        self.blocked_windows.sort(key=lambda w: w.start_minutes)
