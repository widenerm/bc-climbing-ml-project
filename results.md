# Baseline and feature regression

Ordinary least squares with one weekday indicator per day is equivalent to predicting the mean training count for that weekday. The constant comparator predicts the overall training mean. The feature regression is ordinary least squares on weekday indicators, the break flag, break-type indicators (types with at least 5 training dates), term features (spring flag, weeks into term, last 7 days of term), visits 7 and 364 days earlier with missing-record indicators, and the previous 5-date average. Validation fits on train; the exploratory test refits on train plus validation. Errors are recorded visits per retained date.

| Split | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 7.97 | 10.57 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 6.91 | 9.05 | 11.96 |

Before the term features and 7-day lag were added, feature MAE was 8.33 / 7.50 (validation / exploratory test).

Dropping one feature group at a time changes feature MAE as follows (validation / exploratory test):

| Dropped | Validation MAE | Exploratory test MAE |
|---|---:|---:|
| Nothing | 7.97 | 6.91 |
| Break features | 8.28 | 7.40 |
| Term features (all three) | 8.05 | 7.12 |
| Last 7 days of term only | 7.94 | 6.90 |
| 7-day lag | 8.28 | 7.22 |
| 364-day lag | 7.87 | 7.18 |
| 5-date average | 8.27 | 6.77 |

The term features help as a group, but the end-of-term flag adds nothing on its own once weeks into term and the recent average are included. The 364-day lag and the 5-date average each help one split and hurt the other, so their value is uncertain with this much data.

The feature regression is a one-day-ahead forecast because the lag and rolling features use earlier observed counts. The 364-day lag is missing for all of 2022–23, so its indicator in the validation fit also absorbs differences in that first year. Term dates are derived from the retained dates, so the term features share the selection caveat below. The break-date selection rule depends on observed visits, so these are descriptive scores for the filtered sample. The test year is exploratory rather than blind.

## Schedule-cleaned data

The following table evaluates both models on the same dates marked `open = yes` across training variants. Each variant builds its lag, rolling and term features from its own open dates, so closed dates count as missing records. The exploratory test fits on train plus validation.

| Split | Training data | Training dates | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | Original | 467 | 200 | 9.92 | 12.59 | 8.00 | 10.67 | 11.24 |
| Validation | `cleaned-22-23-kept` | 412 | 200 | 9.00 | 11.48 | 7.64 | 9.96 | 10.57 |
| Validation | `cleaned-22-23-removed` | 203 | 200 | 8.36 | 10.49 | 8.07 | 10.30 | 9.91 |
| Exploratory test | Original | 696 | 187 | 9.34 | 11.88 | 6.70 | 8.79 | 11.26 |
| Exploratory test | `cleaned-22-23-kept` | 612 | 187 | 8.34 | 10.74 | 6.49 | 8.50 | 10.52 |
| Exploratory test | `cleaned-22-23-removed` | 403 | 187 | 7.57 | 9.79 | 6.36 | 8.33 | 9.91 |

| Validation fit (200 open dates) | Training dates | Weekday MAE | Feature MAE |
|---|---:|---:|---:|
| `-kept`, 2022–24, with 364-day lag | 412 | 9.00 | 7.64 |
| `-kept`, 2022–24, no 364-day lag | 412 | 9.00 | 7.59 |
| `-kept`, 2023–24 only, with 364-day lag | 203 | 8.36 | 8.26 |
| `-removed`, 2023–24, no 364-day lag | 203 | 8.36 | 8.07 |
| Original dates, original features | 467 | 9.92 | 8.00 |
| Original dates open in `-kept`, original features | 411 | 8.99 | 7.97 |
| Original dates open in `-kept`, `-kept` features | 411 | 8.99 | 7.64 |

| Academic year | Mean visits per open date |
|---|---:|
| 2022–23 | 14.5 |
| 2023–24 | 19.6 |
| 2024–25 | 23.0 |
