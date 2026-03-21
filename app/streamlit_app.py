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
from config import get_cold_start_message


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


# =============================================================================
# Schedule Display
# =============================================================================

def render_schedule(work_start: int, work_end: int):
    """Generate and display the task schedule."""
    st.header("📅 Today's Schedule")

    if not st.session_state.tasks:
        st.info("Add tasks above to generate a schedule.")
        return

    # Create DataFrame from tasks
    tasks_df = pd.DataFrame(st.session_state.tasks)

    # Get predictions
    pipeline = st.session_state.pipeline
    predictions = pipeline.predict(tasks_df)

    # Show predictions
    st.subheader("⏱️ Duration Predictions")
    pred_df = tasks_df[["task_name", "task_category", "estimated_complexity", "priority"]].copy()
    pred_df["Predicted Duration (min)"] = [f"{p:.0f}" for p in predictions]
    st.dataframe(pred_df, use_container_width=True, hide_index=True)

    # Generate schedule
    if st.button("🗓️ Generate Schedule", use_container_width=True):
        constraints = ScheduleConstraints(
            work_start=work_start * 60,
            work_end=work_end * 60,
        )
        scheduler = TaskScheduler(constraints)
        result = scheduler.schedule(tasks_df, predictions)
        st.session_state.schedule_result = (result, scheduler, predictions)

    # Display schedule
    if st.session_state.schedule_result:
        result, scheduler, preds = st.session_state.schedule_result
        summary = scheduler.get_schedule_summary()

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Scheduled", f"{summary['scheduled']}/{summary['total_tasks']}")
        col2.metric("Total Duration", f"{summary['total_duration_minutes']:.0f} min")
        col3.metric("Utilization", f"{summary['utilization_percent']}%")
        col4.metric("Work Window", summary["work_window"])

        # Schedule timeline
        st.subheader("📋 Schedule Timeline")
        scheduled = [t for t in result if t.is_scheduled]
        unscheduled = [t for t in result if not t.is_scheduled]

        if scheduled:
            timeline_data = []
            for task in sorted(scheduled, key=lambda t: t.start_time):
                timeline_data.append({
                    "Time": f"{task.start_formatted} - {task.end_formatted}",
                    "Task": task.task_name,
                    "Category": task.task_category,
                    "Duration": f"{task.predicted_duration:.0f} min",
                    "Priority": f"P{task.priority}",
                })
            st.table(pd.DataFrame(timeline_data))

        if unscheduled:
            st.warning(f"⚠️ {len(unscheduled)} task(s) could not be scheduled today:")
            for task in unscheduled:
                st.write(f"  - {task.task_name}: {task.conflict_reason}")


# =============================================================================
# Feedback Section
# =============================================================================

def render_feedback():
    """Render the feedback collection interface."""
    st.header("✅ Complete Task & Give Feedback")

    if not st.session_state.tasks:
        st.info("Add and schedule tasks first.")
        return

    # Task selector
    task_names = [t["task_name"] for t in st.session_state.tasks]
    selected_task = st.selectbox("Select completed task", task_names)

    if selected_task:
        task_data = next(t for t in st.session_state.tasks if t["task_name"] == selected_task)

        # Get predicted duration
        task_df = pd.DataFrame([task_data])
        predicted = st.session_state.pipeline.predict(task_df)[0]

        st.write(f"**Predicted duration:** {predicted:.0f} minutes")

        # Feedback slider — pre-filled at predicted value
        actual_duration = st.slider(
            "How long did this actually take? (minutes)",
            min_value=5,
            max_value=300,
            value=int(predicted),
            step=5,
            help="Adjust the slider to the actual time spent",
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("📤 Submit Feedback", use_container_width=True):
                collector = st.session_state.feedback_collector
                result = collector.record_feedback(task_data, predicted, actual_duration)

                error_direction = "over" if result["error"] < 0 else "under"
                st.success(
                    f"Feedback recorded! Prediction was {abs(result['error']):.0f} min "
                    f"{error_direction}-estimated ({result['accuracy_pct']:.0f}% accurate)"
                )

                # Remove completed task
                st.session_state.tasks = [
                    t for t in st.session_state.tasks if t["task_name"] != selected_task
                ]

        with col2:
            if st.button("⏭️ Skip Feedback", use_container_width=True):
                st.session_state.tasks = [
                    t for t in st.session_state.tasks if t["task_name"] != selected_task
                ]
                st.info("Task removed. Feedback skipped.")


# =============================================================================
# Prediction vs Actual Chart
# =============================================================================

def render_prediction_chart():
    """Render the Prediction vs Actual analysis chart."""
    st.header("📈 Prediction vs Actual Analysis")

    feedback_df = st.session_state.feedback_collector.get_feedback_dataframe()

    if feedback_df.empty or len(feedback_df) < 2:
        st.info(
            "Complete at least 2 tasks with feedback to see the analysis chart. "
            "This chart shows how well the model predicts task durations over time."
        )
        return

    # Create the scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Chart 1: Scatter Plot ---
    ax1 = axes[0]
    categories = feedback_df["task_category"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
    color_map = dict(zip(categories, colors))

    for cat in categories:
        cat_data = feedback_df[feedback_df["task_category"] == cat]
        ax1.scatter(
            cat_data["predicted_duration"],
            cat_data["actual_duration"],
            c=[color_map[cat]],
            label=cat,
            s=60,
            alpha=0.7,
            edgecolors="white",
            linewidth=0.5,
        )

    # Reference line (perfect prediction)
    max_val = max(
        feedback_df["predicted_duration"].max(),
        feedback_df["actual_duration"].max(),
    ) * 1.1
    ax1.plot([0, max_val], [0, max_val], "k--", alpha=0.4, label="Perfect prediction")

    ax1.set_xlabel("Predicted Duration (min)", fontsize=11)
    ax1.set_ylabel("Actual Duration (min)", fontsize=11)
    ax1.set_title("Predicted vs Actual Duration", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(True, alpha=0.3)

    # --- Chart 2: Error Over Time ---
    ax2 = axes[1]
    feedback_df = feedback_df.reset_index(drop=True)
    ax2.bar(
        range(len(feedback_df)),
        feedback_df["absolute_error"],
        color=[color_map.get(cat, "gray") for cat in feedback_df["task_category"]],
        alpha=0.7,
        edgecolor="white",
        linewidth=0.5,
    )

    # Rolling MAE
    if len(feedback_df) >= 3:
        rolling_mae = feedback_df["absolute_error"].rolling(window=3, min_periods=1).mean()
        ax2.plot(range(len(rolling_mae)), rolling_mae, "r-", linewidth=2, label="Rolling MAE (3)")
        ax2.legend(fontsize=9)

    ax2.set_xlabel("Task Number", fontsize=11)
    ax2.set_ylabel("Absolute Error (min)", fontsize=11)
    ax2.set_title("Prediction Error Over Time", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # MAE metric
    overall_mae = feedback_df["absolute_error"].mean()
    col1, col2, col3 = st.columns(3)
    col1.metric("Overall MAE", f"{overall_mae:.1f} min")
    col2.metric("Total Feedback Points", len(feedback_df))

    # Trend indicator
    if len(feedback_df) >= 6:
        mid = len(feedback_df) // 2
        first_mae = feedback_df.iloc[:mid]["absolute_error"].mean()
        second_mae = feedback_df.iloc[mid:]["absolute_error"].mean()
        improvement = first_mae - second_mae
        col3.metric(
            "Trend",
            f"{second_mae:.1f} min",
            delta=f"{improvement:+.1f} min",
            delta_color="inverse",
        )


# =============================================================================
# Main Application
# =============================================================================

def handle_errors(func):
    """Decorator to handle errors gracefully in Streamlit."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.info("Please try refreshing the page or contact support.")
    return wrapper

def main():
    st.title("🗓️ AI Task Scheduler")
    st.caption("Intelligent task scheduling with ML-powered duration prediction")

    work_start, work_end = render_sidebar()

    # Tabs for main content
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Add Tasks",
        "📅 Schedule",
        "✅ Feedback",
        "📈 Analysis",
    ])

    with tab1:
        render_task_input()

    with tab2:
        render_schedule(work_start, work_end)

    with tab3:
        render_feedback()

    with tab4:
        render_prediction_chart()


if __name__ == "__main__":
    main()
    st.sidebar.divider()
    st.sidebar.caption("Built with ❤️ by nischal202006 & Shashank3312")
