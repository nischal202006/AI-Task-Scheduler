# 🗓️ AI-Based Task Scheduler with Personalized Time Prediction

An intelligent task scheduling system that uses **Machine Learning** to predict task durations
and automatically generate optimized schedules. The system continuously improves through
user feedback, creating a personalized experience over time.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)

## ✨ Key Features

- **🤖 ML Duration Prediction** — Random Forest model predicts how long each task will take
- **📅 Smart Scheduling** — Priority-based scheduling with constraint support (blocked windows, breaks)
- **🔄 Feedback Loop** — One-click feedback collection for continuous model improvement
- **📈 Prediction Analysis** — Visual charts showing prediction accuracy over time
- **🥶 Cold Start Handling** — Graceful degradation for new users with global averages

## 🛠️ Tech Stack

| Tool | Role |
|------|------|
| Python 3.10+ | Core language |
| pandas | Data manipulation |
| scikit-learn | ML model (Random Forest) |
| Streamlit | Web interface |
| matplotlib | Visualization |
| joblib | Model persistence |

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/nischal202006/AI-Task-Scheduler.git
cd AI-Task-Scheduler

# Install dependencies
pip install -r requirements.txt

# Generate initial training data
python data/generate_data.py

# Train the ML model
python models/ml_model.py

# Launch the app
streamlit run app/streamlit_app.py
```

### Usage

1. **Add Tasks** — Fill in task name, category, complexity, priority, and deadline
2. **View Predictions** — See ML-predicted durations for each task
3. **Generate Schedule** — Click to create an optimized schedule
4. **Give Feedback** — After completing a task, report actual duration via slider
5. **Track Accuracy** — Visit the Analysis tab to see prediction improvement over time

## 📁 Project Structure

```
AI-Task-Scheduler/
├── app/
│   └── streamlit_app.py          # Streamlit web application
├── data/
│   ├── generate_data.py          # Synthetic data generator
│   ├── task_history.csv          # Task history (training data)
│   └── feedback_log.csv          # Prediction vs actual log
├── models/
│   ├── baseline_model.py         # Baseline predictor (category means)
│   ├── ml_model.py               # Random Forest predictor
│   └── model_utils.py            # Feature engineering utilities
├── scheduler/
│   ├── scheduler.py              # Core scheduling algorithm
│   └── constraints.py            # Time constraints (blocked windows, breaks)
├── feedback/
│   ├── feedback_collector.py     # Feedback collection pipeline
│   └── retrain.py                # Model retraining pipeline
├── tests/
│   ├── test_model.py             # ML model tests
│   ├── test_scheduler.py         # Scheduler tests
│   └── test_feedback.py          # Feedback pipeline tests
├── docs/
│   └── ML_DOCUMENTATION.md       # Detailed ML documentation
├── config.py                     # Central configuration
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🧠 How It Works

### ML Model

The system uses a **Random Forest Regressor** trained on task features:
- Task category (coding, writing, research, etc.)
- Estimated complexity (1-5)
- Time of day and day of week
- Deadline urgency
- Historical average for similar tasks

See [ML Documentation](docs/ML_DOCUMENTATION.md) for full technical details.

### Cold Start Strategy

| Phase | Tasks | Strategy |
|-------|-------|----------|
| Cold Start | 0-9 | Global category averages |
| Transition | 10-24 | Blended (global + personal) |
| Personalized | 25+ | Fully personalized ML model |

### Scheduling Algorithm

1. Sort tasks by priority (highest first) and deadline urgency
2. Allocate time slots sequentially
3. Respect constraints: blocked windows, max consecutive work hours
4. Insert mandatory breaks when needed
5. Report unschedulable tasks with reasons

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

## 👥 Team

| Member | Role | Focus Areas |
|--------|------|-------------|
| [nischal202006](https://github.com/nischal202006) | ML & Backend | Data schema, ML model, scheduling algorithm, analysis charts |
| [Shashank3312](https://github.com/Shashank3312) | App & Integration | Data generation, feedback pipeline, Streamlit UI, testing |

## 📄 License

This project was developed as an academic project. All rights reserved.
