# Baseline and feature regression

Ordinary least squares with one weekday indicator per day is equivalent to predicting the mean training count for that weekday. The constant comparator predicts the overall training mean. The feature regression is ordinary least squares on weekday indicators, the break flag, break-type indicators (types with at least 5 training dates), visits 364 days earlier with a missing-record indicator, and the previous 5-date average. Validation fits on train; the exploratory test refits on train plus validation. Errors are recorded visits per retained date.

| Split | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 8.33 | 10.95 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 7.50 | 9.81 | 11.96 |

Dropping one feature group at a time raises feature MAE as follows (validation / exploratory test): without break features 8.47 / 7.86, without the 364-day lag 8.45 / 7.95, without the 5-date average 8.68 / 7.77.

The feature regression is a one-day-ahead forecast because the lag and rolling features use earlier observed counts. The 364-day lag is missing for all of 2022–23, so its indicator in the validation fit also absorbs differences in that first year. The break-date selection rule depends on observed visits, so these are descriptive scores for the filtered sample. The test year is exploratory rather than blind.
