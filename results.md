# Initial weekday baseline

Ordinary least squares with one weekday indicator per day is equivalent to predicting the mean training count for that weekday. The constant comparator predicts the overall training mean. Validation fits on train; the exploratory test refits on train plus validation. Errors are recorded visits per retained date.

| Split | Dates | Weekday MAE | Weekday RMSE | Constant MAE |
|---|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 11.96 |

The break-date selection rule depends on observed visits, so these are descriptive scores for the filtered sample. The test year is exploratory rather than blind.
