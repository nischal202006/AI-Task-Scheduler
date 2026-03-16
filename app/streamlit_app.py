"""
AI Task Scheduler — Streamlit Application

Main web interface for the AI-based task scheduling system.
Features:
- Task input form with category, complexity, and deadline
- ML-powered duration predictions
- Automated schedule display
- Feedback collection with slider
- Prediction vs Actual analysis chart
- Model performance dashboard
"""

import os
import sys

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.ml_model import TaskDurationPredictor
from models.baseline_model import BaselineModel
from scheduler.scheduler import TaskScheduler
from scheduler.constraints import ScheduleConstraints
from feedback.feedback_collector import FeedbackCollector
from feedback.retrain import RetrainingPipeline


# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="AI Task Scheduler",
    page_icon="🗓️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Initialize Session State
# =============================================================================

def init_session_state():
    """Initialize all session state variables."""
    if "pipeline" not in st.session_state:
        pipeline = RetrainingPipeline()
        pipeline.initialize()
        st.session_state.pipeline = pipeline

    if "feedback_collector" not in st.session_state:
        st.session_state.feedback_collector = FeedbackCollector()

    if "tasks" not in st.session_state:
        st.session_state.tasks = []

    if "schedule_result" not in st.session_state:
        st.session_state.schedule_result = None


init_session_state()


# =============================================================================
# Sidebar — Model Status & Settings
# =============================================================================

def render_sidebar():
    """Render the sidebar with model status and settings."""
    st.sidebar.title("🤖 Model Status")

    status = st.session_state.pipeline.get_status()

    # Phase indicator
    phase_emoji = {"cold_start": "🥶", "transition": "🔄", "personalized": "🎯"}
    phase_label = {"cold_start": "Cold Start", "transition": "Transitioning", "personalized": "Personalized"}

    st.sidebar.metric(
        "Prediction Phase",
        phase_label.get(status["phase"], "Unknown"),
    )

    st.sidebar.progress(
        min(status["progress_to_personal"] / 100, 1.0),
        text=f"{status['task_count']} / {status['full_personal_threshold']} tasks for full personalization"
    )

    if status["phase"] == "transition":
        st.sidebar.info(
            f"Blending: {status['blending_alpha']:.0%} personal, "
            f"{1 - status['blending_alpha']:.0%} global"
        )

    st.sidebar.divider()

    # Feedback stats
    st.sidebar.title("📊 Feedback Stats")
    feedback_stats = st.session_state.feedback_collector.get_feedback_stats()

    if feedback_stats["total_feedback"] > 0:
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Total Feedback", feedback_stats["total_feedback"])
        col2.metric("Overall MAE", f"{feedback_stats['overall_mae']:.1f} min")

        streak = st.session_state.feedback_collector.get_streak()
        if streak > 0:
            st.sidebar.success(f"🔥 {streak} tasks logged — your predictions are improving!")
    else:
        st.sidebar.info("No feedback collected yet. Complete tasks to improve predictions!")

    st.sidebar.divider()

    # Retrain button
    st.sidebar.title("⚙️ Settings")
    if st.sidebar.button("🔄 Retrain Model", use_container_width=True):
        with st.spinner("Retraining model..."):
            result = st.session_state.pipeline.retrain()
            if result["status"] == "success":
                st.sidebar.success(f"Model retrained! MAE: {result['metrics']['test']['mae']:.1f} min")
            else:
                st.sidebar.warning(result.get("message", "Retraining skipped"))

    # Schedule settings
    st.sidebar.subheader("Schedule Settings")
    work_start = st.sidebar.slider("Work Start Hour", 6, 12, config.WORK_START_HOUR)
    work_end = st.sidebar.slider("Work End Hour", 17, 23, config.WORK_END_HOUR)

    return work_start, work_end


# =============================================================================
# Main Content — Task Input
# =============================================================================

def render_task_input():
    """Render the task input form."""
    st.header("📝 Add New Task")

    with st.form("task_form", clear_on_submit=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            task_name = st.text_input("Task Name", placeholder="e.g., Fix login bug")
            task_category = st.selectbox("Category", config.TASK_CATEGORIES)

        with col2:
            complexity = st.slider("Complexity", 1, 5, 3, help="1=Easy, 5=Very Hard")
            priority = st.slider("Priority", 1, 5, 3, help="1=Highest, 5=Lowest")

        with col3:
            deadline_hours = st.number_input("Deadline (hours)", min_value=1.0, max_value=168.0, value=24.0)
            time_of_day = st.selectbox("Planned Time", config.TIMES_OF_DAY)

        submitted = st.form_submit_button("➕ Add Task", use_container_width=True)

        if submitted and task_name:
            import datetime
            day_name = datetime.datetime.now().strftime("%A")

            # Compute historical average for this category
            hist_avg = 0.0
            if os.path.exists(config.TASK_HISTORY_FILE):
                history = pd.read_csv(config.TASK_HISTORY_FILE)
                similar = history[history["task_category"] == task_category]
                if len(similar) >= 3:
                    hist_avg = similar[config.TARGET_COLUMN].tail(5).mean()

            task = {
                "task_id": len(st.session_state.tasks) + 1,
                "task_name": task_name,
                "task_category": task_category,
                "estimated_complexity": complexity,
                "day_of_week": day_name,
                "time_of_day": time_of_day,
                "deadline_urgency_hours": deadline_hours,
                "task_word_count": len(task_name.split()) * 10,
                "historical_avg_similar": round(hist_avg, 1),
                "priority": priority,
            }
            st.session_state.tasks.append(task)
            st.success(f"✅ Added: {task_name}")



# Schedule, feedback, and analysis sections — in progress

def main():
    st.title("🗓️ AI Task Scheduler")
    st.caption("Intelligent task scheduling with ML-powered duration prediction")

    work_start, work_end = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Add Tasks",
        "📅 Schedule",
        "✅ Feedback",
        "📈 Analysis",
    ])

    with tab1:
        render_task_input()

    with tab2:
        st.header("📅 Today's Schedule")
        st.info("Schedule display — connecting to backend...")

    with tab3:
        st.header("✅ Feedback")
        st.info("Feedback collection — in progress...")

    with tab4:
        st.header("📈 Analysis")
        st.info("Prediction vs Actual chart — in progress...")

if __name__ == "__main__":
    main()
