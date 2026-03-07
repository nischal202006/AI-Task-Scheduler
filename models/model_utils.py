"""
Feature Engineering and Model Utilities for AI Task Scheduler.

Handles:
- Feature encoding (one-hot for categoricals, scaling for numericals)
- Train/test splitting
- Cross-validation evaluation
- Model persistence (save/load with joblib)
"""

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

warnings.filterwarnings("ignore", category=UserWarning)


def build_preprocessor() -> ColumnTransformer:
    """
    Build a column transformer that handles mixed feature types.

    - Categorical features: One-hot encoded
    - Numerical features: Standard scaled
    """
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, config.CATEGORICAL_FEATURES),
            ("num", numerical_transformer, config.NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Extract feature matrix X and target vector y from DataFrame.

    Args:
        df: Full DataFrame with all columns

    Returns:
        Tuple of (X DataFrame with feature columns, y Series with target)
    """
    X = df[config.FEATURE_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].copy()
    return X, y


def split_data(df: pd.DataFrame, test_size: float = None) -> tuple:
    """
    Split data into train and test sets.

    Args:
        df: Full DataFrame
        test_size: Fraction for test set (default from config)

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if test_size is None:
        test_size = config.TEST_SPLIT_RATIO

    X, y = prepare_features(df)
    return train_test_split(X, y, test_size=test_size, random_state=42)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Evaluate a trained model on test data.

    Returns dict with MAE, RMSE, MAPE, and R² metrics.
    """
    predictions = model.predict(X_test)
    actual = y_test.values

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mape = np.mean(np.abs((actual - predictions) / np.maximum(actual, 1))) * 100

    # R² score
    ss_res = np.sum((actual - predictions) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "r2": round(r2, 4),
        "n_samples": len(actual),
    }


def cross_validate(model, X: pd.DataFrame, y: pd.Series, cv: int = None) -> dict:
    """
    Perform k-fold cross-validation.

    Returns dict with mean and std of MAE across folds.
    """
    if cv is None:
        cv = config.CROSS_VALIDATION_FOLDS

    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    return {
        "cv_mae_mean": round(-scores.mean(), 2),
        "cv_mae_std": round(scores.std(), 2),
        "cv_folds": cv,
        "fold_scores": [-round(s, 2) for s in scores],
    }


def save_model(model, filepath: str = None) -> str:
    """Save trained model to disk using joblib."""
    if filepath is None:
        filepath = config.TRAINED_MODEL_FILE

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    size_kb = os.path.getsize(filepath) / 1024
    print(f"  ✓ Model saved to {filepath} ({size_kb:.1f} KB)")
    return filepath


def load_model(filepath: str = None):
    """Load a trained model from disk."""
    if filepath is None:
        filepath = config.TRAINED_MODEL_FILE

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No model found at {filepath}")

    model = joblib.load(filepath)
    print(f"  ✓ Model loaded from {filepath}")
    return model
