# ML Model Documentation — AI Task Scheduler

## Overview

The AI Task Scheduler uses a **Random Forest Regressor** to predict how long a task
will take based on historical data and task features. The model improves over time
through a feedback loop where users report actual task durations.

## Architecture

```
User Input → Feature Engineering → Random Forest → Predicted Duration
                                                          ↓
                                              Scheduling Engine
                                                          ↓
                                              User Feedback (actual time)
                                                          ↓
                                              Retrain Model (improved)
```

## Features Used

| Feature | Type | Importance | Description |
|---------|------|-----------|-------------|
| `task_category` | Categorical | HIGH | Type of task (coding, writing, research, etc.) |
| `estimated_complexity` | Integer (1-5) | HIGH | User-rated difficulty |
| `historical_avg_similar` | Float | HIGH | Average duration of similar past tasks |
| `deadline_urgency_hours` | Float | MEDIUM | Hours until deadline |
| `day_of_week` | Categorical | MEDIUM | Monday–Sunday |
| `time_of_day` | Categorical | MEDIUM | morning/afternoon/evening/night |
| `task_word_count` | Integer | LOW | Proxy for writing/reading tasks |

## Model Selection

### Why Random Forest?

1. **Handles mixed feature types** — Categorical + numerical without manual encoding issues
2. **Resistant to overfitting** — Especially on small datasets (< 200 records)
3. **Feature importance** — Built-in `feature_importances_` for model explainability
4. **No hyperparameter sensitivity** — Works well with default parameters
5. **Fast training** — Sub-second training on our dataset size

### Baseline Comparison

| Model | MAE (min) | RMSE (min) | Notes |
|-------|-----------|-----------|-------|
| Category Mean (baseline) | ~18-22 | ~25-28 | Simple average per category |
| Random Forest | ~12-16 | ~18-22 | Consistent improvement over baseline |

## Cold Start Strategy

New users have no task history. We handle this with a three-phase approach:

### Phase 1: Cold Start (< 10 tasks)
- Use **global average** durations per category
- No ML model involved
- Show user: *"Complete 10 tasks to unlock personalized predictions"*

### Phase 2: Transition (10-25 tasks)
- **Blend** global averages with ML predictions
- Formula: `prediction = α × ML_prediction + (1-α) × global_average`
- α increases linearly from 0 to 1 as task count grows

### Phase 3: Fully Personalized (25+ tasks)
- Use ML model exclusively
- Model trained on user's own task history
- Best prediction accuracy

## Feedback Loop

The feedback loop is the core innovation of this project:

1. User completes a task
2. Slider appears pre-filled at the predicted duration
3. User adjusts to actual duration (1-2 clicks)
4. Data point appended to training set
5. Model can be retrained with new data

### Why This Matters

Without feedback, the model is static. With feedback:
- Predictions become personalized to the user
- The Prediction vs Actual chart shows visible improvement
- Users feel invested in the system

## Evaluation Metrics

- **MAE (Mean Absolute Error)**: Average prediction error in minutes. Primary metric.
- **RMSE (Root Mean Square Error)**: Penalizes large errors more than MAE.
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error.
- **R² (Coefficient of Determination)**: How much variance the model explains.

## Retraining

- Triggered manually via the "Retrain Model" button in the Streamlit sidebar
- Automatically saves model versions with timestamps
- Compares new model against previous version
- Uses cross-validation (5-fold) to estimate generalization performance
