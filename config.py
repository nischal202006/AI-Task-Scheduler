"""
Configuration and constants for the AI Task Scheduler.

This module defines the data schema, feature columns, model parameters,
and scheduling constants used throughout the project.
"""

# =============================================================================
# Data Schema — Task History CSV Columns
# =============================================================================
# Agreed upon by both team members on Day 1.
# Changing column names will break ML + scheduler integration.

TASK_COLUMNS = [
    "task_id",
    "task_name",
    "task_category",          # Categorical: coding, writing, research, meeting, design, study
    "estimated_complexity",   # Integer 1-5: user self-rated difficulty
    "day_of_week",            # Categorical: Monday-Sunday
    "time_of_day",            # Categorical: morning, afternoon, evening, night
    "deadline_urgency_hours", # Float: hours until deadline
    "task_word_count",        # Integer: proxy for writing/reading tasks
    "historical_avg_similar", # Float: avg duration of similar past tasks (0 if cold start)
    "priority",               # Integer 1-5: 1=highest priority
    "actual_duration_minutes",# Float: ground truth (target variable)
]

# Feature columns used by the ML model
FEATURE_COLUMNS = [
    "task_category",
    "estimated_complexity",
    "day_of_week",
    "time_of_day",
    "deadline_urgency_hours",
    "task_word_count",
    "historical_avg_similar",
]

# Target variable
TARGET_COLUMN = "actual_duration_minutes"

# Categorical features that need encoding
CATEGORICAL_FEATURES = ["task_category", "day_of_week", "time_of_day"]

# Numerical features
NUMERICAL_FEATURES = [
    "estimated_complexity",
    "deadline_urgency_hours",
    "task_word_count",
    "historical_avg_similar",
]

# =============================================================================
# Task Categories
# =============================================================================

TASK_CATEGORIES = ["coding", "writing", "research", "meeting", "design", "study"]

COMPLEXITY_RANGE = (1, 5)
PRIORITY_RANGE = (1, 5)

DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

TIMES_OF_DAY = ["morning", "afternoon", "evening", "night"]

# =============================================================================
# ML Model Parameters
# =============================================================================

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

TEST_SPLIT_RATIO = 0.2
CROSS_VALIDATION_FOLDS = 5

# =============================================================================
# Cold Start Thresholds
# =============================================================================

COLD_START_THRESHOLD = 10      # Tasks needed before personalized predictions
FULL_PERSONAL_THRESHOLD = 25   # Tasks needed for fully personalized model
BLENDING_ALPHA_MIN = 0.0       # Weight for personal model at cold start
BLENDING_ALPHA_MAX = 1.0       # Weight for personal model at full personalization

# =============================================================================
# Scheduling Constants
# =============================================================================

WORK_START_HOUR = 9            # 9:00 AM
WORK_END_HOUR = 21             # 9:00 PM
SLOT_DURATION_MINUTES = 15     # Minimum scheduling granularity
MAX_CONSECUTIVE_HOURS = 2.0    # Max hours before mandatory break
BREAK_DURATION_MINUTES = 15    # Break duration after max consecutive work

# Default blocked windows (24-hour format)
DEFAULT_BLOCKED_WINDOWS = [
    (12, 0, 13, 0),   # Lunch: 12:00 - 13:00
]

# =============================================================================
# File Paths
# =============================================================================

DATA_DIR = "data"
MODEL_DIR = "models"
TASK_HISTORY_FILE = "data/task_history.csv"
FEEDBACK_LOG_FILE = "data/feedback_log.csv"
TRAINED_MODEL_FILE = "models/trained_model.pkl"

# =============================================================================
# Feature Engineering Rationale
# =============================================================================
# task_category: Strongest predictor — different task types have fundamentally
#   different duration distributions (coding avg 90min vs meeting avg 45min)
# estimated_complexity: User's self-assessment; high correlation with duration
# historical_avg_similar: Enables personalization; computed per-user per-category
# day_of_week / time_of_day: Captures productivity patterns (Monday effect, etc.)
# deadline_urgency_hours: Parkinson's law — work expands to fill available time
# task_word_count: Weak feature, but useful for writing-heavy tasks

# =============================================================================
# UI Messages for Cold Start Progress
# =============================================================================

COLD_START_MESSAGES = {
    0: "🥶 Getting started — add tasks to begin learning!",
    5: "📊 5 tasks logged — building your profile...",
    10: "🔄 10 tasks — ML predictions are now active!",
    15: "📈 15 tasks — predictions becoming personalized...",
    20: "🎯 20 tasks — almost fully personalized!",
    25: "✅ 25+ tasks — fully personalized predictions active!",
}

def get_cold_start_message(task_count: int) -> str:
    """Get the appropriate cold start message for the current task count."""
    milestones = sorted(COLD_START_MESSAGES.keys(), reverse=True)
    for milestone in milestones:
        if task_count >= milestone:
            return COLD_START_MESSAGES[milestone]
    return COLD_START_MESSAGES[0]
