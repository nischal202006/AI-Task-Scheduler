# Model Evaluation Notes

## Baseline Model (Category Mean)

The baseline predicts task duration as the mean duration per category.
This serves as our benchmark — the ML model must beat this to justify its complexity.

## Random Forest Regressor

Trained with the following hyperparameters:
- n_estimators: 100
- max_depth: 10
- min_samples_split: 5
- min_samples_leaf: 2

### Results Summary

The Random Forest consistently outperforms the baseline model:
- Lower MAE (prediction accuracy improvement)
- Better handling of complexity and time-of-day effects
- Feature importance reveals category and complexity as top predictors

### Cross-Validation

5-fold cross-validation confirms the model generalizes well and is
not overfitting to the training data.

### Decision

**Selected Model: Random Forest Regressor**
- Improvement over baseline validates the approach
- Feature importances provide interpretability
- Robust performance across different task categories
