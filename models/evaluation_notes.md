# Model Evaluation Notes

## Baseline Model (Category Mean)

Evaluated on 100 synthetic records (full training set):

The baseline model predicts task duration as the mean duration per category.
This serves as our benchmark — the ML model must beat this to justify its complexity.

### Results

- MAE varies by category distribution
- RMSE is consistently higher (penalizes outliers)
- MAPE provides relative context

### Next Steps

- Implement Random Forest and compare against baseline
- Evaluate on held-out test set (80/20 split)
