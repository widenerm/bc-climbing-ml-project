# Initial weekday baseline

Ordinary least squares with one weekday indicator per day is equivalent to predicting the mean training count for that weekday. The constant comparator predicts the overall training mean. Validation fits on train; the exploratory test refits on train plus validation. Errors are recorded visits per retained date.

| Split | Dates | Weekday MAE | Weekday RMSE | Constant MAE |
|---|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 11.96 |

The break-date selection rule depends on observed visits, so these are descriptive scores for the filtered sample. The test year is exploratory rather than blind.

## Cleaned data

Same model, trained and scored on `open = yes` dates only. The exploratory test trains on train plus validation.

| Split | Training data | Training dates | Dates | Weekday MAE | Weekday RMSE |
|---|---|---:|---:|---:|---:|
| Validation | Original | 467 | 200 | 9.92 | 12.59 |
| Validation | `cleaned-22-23-kept` | 412 | 200 | 9.00 | 11.48 |
| Validation | `cleaned-22-23-removed` | 203 | 200 | 8.36 | 10.49 |
| Exploratory test | Original | 696 | 187 | 9.34 | 11.88 |
| Exploratory test | `cleaned-22-23-kept` | 612 | 187 | 8.34 | 10.74 |
| Exploratory test | `cleaned-22-23-removed` | 403 | 187 | 7.57 | 9.79 |
