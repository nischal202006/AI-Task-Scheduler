"""
Synthetic Data Generator for AI Task Scheduler.

Generates realistic task records for initial model training.
Each record simulates a task with features that influence duration.

Usage:
    python data/generate_data.py [--num_records 100] [--output data/task_history.csv]
"""

import argparse
import random
import sys
import os

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Seed for reproducibility
random.seed(42)
np.random.seed(42)


# Duration distributions per category (mean, std in minutes)
CATEGORY_DURATION_PROFILES = {
    "coding":   {"base_mean": 90, "base_std": 30, "complexity_factor": 15},
    "writing":  {"base_mean": 60, "base_std": 20, "complexity_factor": 12},
    "research": {"base_mean": 75, "base_std": 25, "complexity_factor": 10},
    "meeting":  {"base_mean": 45, "base_std": 15, "complexity_factor": 5},
    "design":   {"base_mean": 70, "base_std": 20, "complexity_factor": 12},
    "study":    {"base_mean": 55, "base_std": 18, "complexity_factor": 10},
}

# Time-of-day multiplier (simulates focus levels)
TIME_MULTIPLIERS = {
    "morning":   0.90,   # Most focused
    "afternoon": 1.05,   # Post-lunch dip
    "evening":   1.10,   # Moderate fatigue
    "night":     1.20,   # Higher fatigue
}

# Day-of-week multiplier
DAY_MULTIPLIERS = {
    "Monday":    1.10,   # Slow start to week
    "Tuesday":   0.95,
    "Wednesday": 0.95,
    "Thursday":  1.00,
    "Friday":    1.05,   # Weekend anticipation
    "Saturday":  1.00,
    "Sunday":    1.10,   # Lower motivation
}


def generate_task_name(category: str, task_id: int) -> str:
    """Generate a realistic task name based on category."""
    task_names = {
        "coding": [
            "Fix login bug", "Implement API endpoint", "Refactor database module",
            "Add unit tests", "Build data pipeline", "Optimize query performance",
            "Create REST controller", "Debug memory leak", "Setup CI pipeline",
            "Implement caching layer", "Add input validation", "Write migration script",
        ],
        "writing": [
            "Draft project report", "Write documentation", "Create user guide",
            "Update README", "Write blog post", "Prepare presentation slides",
            "Draft email template", "Write meeting notes", "Create FAQ document",
            "Technical specification", "Review and edit paper", "Write tutorial",
        ],
        "research": [
            "Literature review", "Compare ML frameworks", "Analyze competitor features",
            "Study new algorithm", "Research best practices", "Evaluate cloud services",
            "Investigate performance issue", "Survey user feedback", "Benchmark tools",
            "Read research paper", "Explore new library", "Prototype approach",
        ],
        "meeting": [
            "Team standup", "Sprint planning", "Design review",
            "Client call", "Retrospective", "1-on-1 with mentor",
            "Brainstorming session", "Demo presentation", "Project kickoff",
            "Architecture discussion", "Code review session", "Status update",
        ],
        "design": [
            "Create wireframe", "Design UI mockup", "Plan system architecture",
            "Design database schema", "Create user flow diagram", "Prototype UI",
            "Review design specs", "Create style guide", "Design API contract",
            "Plan feature layout", "Sketch dashboard", "Design notification system",
        ],
        "study": [
            "Study ML concepts", "Practice algorithms", "Learn new framework",
            "Review course material", "Complete tutorial", "Study documentation",
            "Practice coding problems", "Review design patterns", "Learn testing methods",
            "Study data structures", "Practice SQL queries", "Review security concepts",
        ],
    }
    names = task_names.get(category, ["General task"])
    return names[task_id % len(names)]


def generate_duration(
    category: str,
    complexity: int,
    time_of_day: str,
    day_of_week: str,
    deadline_urgency: float,
) -> float:
    """
    Generate a realistic task duration based on features.

    The duration is influenced by:
    - Category base duration
    - Complexity multiplier
    - Time of day (focus level)
    - Day of week (motivation)
    - Deadline urgency (pressure effect)
    - Random noise
    """
    profile = CATEGORY_DURATION_PROFILES[category]

    # Base duration from category
    base = profile["base_mean"]

    # Complexity effect (higher complexity → longer duration)
    complexity_effect = (complexity - 3) * profile["complexity_factor"]

    # Time and day multipliers
    time_mult = TIME_MULTIPLIERS[time_of_day]
    day_mult = DAY_MULTIPLIERS[day_of_week]

    # Deadline pressure: tight deadlines slightly speed up work
    urgency_factor = 1.0
    if deadline_urgency < 4:
        urgency_factor = 0.90  # Rush mode
    elif deadline_urgency < 12:
        urgency_factor = 0.95  # Moderate pressure
    elif deadline_urgency > 48:
        urgency_factor = 1.05  # Low urgency, slower pace

    # Combine all factors
    duration = (base + complexity_effect) * time_mult * day_mult * urgency_factor

    # Add random noise (normal distribution)
    noise = np.random.normal(0, profile["base_std"] * 0.4)
    duration += noise

    # Clamp to reasonable range
    return max(10, round(duration, 1))


def generate_dataset(num_records: int = 100) -> pd.DataFrame:
    """Generate a complete synthetic dataset."""
    records = []

    for i in range(num_records):
        category = random.choice(config.TASK_CATEGORIES)
        complexity = random.randint(*config.COMPLEXITY_RANGE)
        day = random.choice(config.DAYS_OF_WEEK)
        time = random.choice(config.TIMES_OF_DAY)
        priority = random.randint(*config.PRIORITY_RANGE)
        deadline_urgency = round(random.uniform(1, 72), 1)
        word_count = random.randint(0, 500) if category in ["writing", "research", "study"] else random.randint(0, 50)

        # Historical average: 0 for first few tasks, then computed
        hist_avg = 0.0
        similar_tasks = [r for r in records if r["task_category"] == category]
        if len(similar_tasks) >= 3:
            hist_avg = round(
                np.mean([t["actual_duration_minutes"] for t in similar_tasks[-5:]]), 1
            )

        duration = generate_duration(category, complexity, time, day, deadline_urgency)

        records.append({
            "task_id": i + 1,
            "task_name": generate_task_name(category, i),
            "task_category": category,
            "estimated_complexity": complexity,
            "day_of_week": day,
            "time_of_day": time,
            "deadline_urgency_hours": deadline_urgency,
            "task_word_count": word_count,
            "historical_avg_similar": hist_avg,
            "priority": priority,
            "actual_duration_minutes": duration,
        })

    df = pd.DataFrame(records)
    return df


def validate_dataset(df: pd.DataFrame) -> bool:
    """Validate generated dataset for data quality."""
    assert len(df) > 0, "Dataset is empty"
    assert not df.isnull().any().any(), "Dataset contains null values"
    assert (df["actual_duration_minutes"] > 0).all(), "Negative durations found"
    assert (df["estimated_complexity"].between(1, 5)).all(), "Complexity out of range"
    assert (df["priority"].between(1, 5)).all(), "Priority out of range"
    assert df["task_category"].isin(config.TASK_CATEGORIES).all(), "Invalid category"

    print(f"  ✓ Dataset validation passed ({len(df)} records)")
    print(f"  ✓ Duration range: {df['actual_duration_minutes'].min():.0f} - {df['actual_duration_minutes'].max():.0f} min")
    print(f"  ✓ Category distribution:")
    for cat in config.TASK_CATEGORIES:
        count = len(df[df["task_category"] == cat])
        print(f"      {cat}: {count} records")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic task data")
    parser.add_argument("--num_records", type=int, default=100, help="Number of records")
    parser.add_argument("--output", type=str, default=config.TASK_HISTORY_FILE, help="Output CSV path")
    args = parser.parse_args()

    print(f"Generating {args.num_records} synthetic task records...")
    df = generate_dataset(args.num_records)
    validate_dataset(df)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\n✓ Dataset saved to {args.output}")


def check_category_balance(df: pd.DataFrame, min_per_category: int = 5) -> bool:
    """Verify each category has minimum representation."""
    counts = df["task_category"].value_counts()
    for cat in config.TASK_CATEGORIES:
        if counts.get(cat, 0) < min_per_category:
            print(f"  ⚠ Category '{cat}' has only {counts.get(cat, 0)} records (min: {min_per_category})")
            return False
    return True
