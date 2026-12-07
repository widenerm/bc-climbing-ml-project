# Baseline and feature regression

Ordinary least squares with one weekday indicator per day is equivalent to predicting the mean training count for that weekday. The constant comparator predicts the overall training mean. The feature regression is ordinary least squares on weekday indicators, the break flag, break-type indicators (types with at least 5 training dates), term features (spring flag, weeks into term, first 7 days of term, last 7 days of term), a competition-day flag, visits 7 and 364 days earlier with missing-record indicators, and the previous 5-date average. Validation fits on train; the exploratory test refits on train plus validation. Errors are recorded visits per retained date.

| Split | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 7.94 | 10.52 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 6.70 | 8.55 | 11.96 |

Before the term features and 7-day lag were added, feature MAE was 8.33 / 7.50 (validation / exploratory test). Before the first-week and competition-day flags were added, it was 7.97 / 6.91.

Dropping one feature group at a time changes feature MAE as follows (validation / exploratory test):

| Dropped | Validation MAE | Exploratory test MAE |
|---|---:|---:|
| Nothing | 7.94 | 6.70 |
| Break features | 8.06 | 7.08 |
| Term features (all four) | 8.05 | 6.90 |
| First 7 days of term only | 7.97 | 6.69 |
| Last 7 days of term only | 7.92 | 6.69 |
| Competition day | 7.94 | 6.91 |
| 7-day lag | 8.21 | 7.01 |
| 364-day lag | 7.83 | 6.97 |
| 5-date average | 8.32 | 6.56 |

The term features help as a group, but neither the first-week nor the end-of-term flag adds much on its own once weeks into term and the recent average are included. The competition-day flag is dropped from the validation fit because no training date is a competition; in the exploratory-test fit it lowers MAE from 6.91 to 6.70, but its coefficient (+25 visits) rests on a single training date (2025-04-12), so treat that gain with caution. The 364-day lag and the 5-date average each help one split and hurt the other, so their value is uncertain with this much data.

The feature regression is a one-day-ahead forecast because the lag and rolling features use earlier observed counts. The 364-day lag is missing for all of 2022–23, so its indicator in the validation fit also absorbs differences in that first year. Term dates are derived from the retained dates, so the term features share the selection caveat below. The break-date selection rule depends on observed visits, so these are descriptive scores for the filtered sample. The test year is exploratory rather than blind.

## Schedule-cleaned data

The following table evaluates both models on the same dates marked `open = yes` across training variants. Each variant builds its lag, rolling and term features from its own open dates, so closed dates count as missing records. The exploratory test fits on train plus validation.

| Split | Training data | Training dates | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | Original | 467 | 200 | 9.92 | 12.59 | 7.97 | 10.62 | 11.24 |
| Validation | `cleaned-22-23-kept` | 412 | 200 | 9.00 | 11.48 | 7.53 | 9.80 | 10.57 |
| Validation | `cleaned-22-23-removed` | 203 | 200 | 8.36 | 10.49 | 7.93 | 10.12 | 9.91 |
| Exploratory test | Original | 696 | 187 | 9.34 | 11.88 | 6.49 | 8.21 | 11.26 |
| Exploratory test | `cleaned-22-23-kept` | 612 | 187 | 8.34 | 10.74 | 6.18 | 7.95 | 10.52 |
| Exploratory test | `cleaned-22-23-removed` | 403 | 187 | 7.57 | 9.79 | 6.10 | 7.91 | 9.91 |

| Validation fit (200 open dates) | Training dates | Weekday MAE | Feature MAE |
|---|---:|---:|---:|
| `-kept`, 2022–24, with 364-day lag | 412 | 9.00 | 7.53 |
| `-kept`, 2022–24, no 364-day lag | 412 | 9.00 | 7.53 |
| `-kept`, 2023–24 only, with 364-day lag | 203 | 8.36 | 8.23 |
| `-removed`, 2023–24, no 364-day lag | 203 | 8.36 | 7.93 |
| Original dates, original features | 467 | 9.92 | 7.97 |
| Original dates open in `-kept`, original features | 411 | 8.99 | 7.87 |
| Original dates open in `-kept`, `-kept` features | 411 | 8.99 | 7.53 |

| Academic year | Mean visits per open date |
|---|---:|
| 2022–23 | 14.5 |
| 2023–24 | 19.6 |
| 2024–25 | 23.0 |

## ARIMA

A seasonal ARIMA with a 7-day period, fitted to the visit series alone with no break, term or lag features. Candidate orders (p, d, q) with p from 0 to 2, d of 0 or 1 and q of 0 or 1, each combined with one of three seasonal specifications, were fitted on the training dates before the last 90 and scored by one-day-ahead MAE on those 90 days. The best candidate was refitted on all training dates. Chosen order: validation ARIMA(2,1,1)x(0,1,1)7, exploratory test ARIMA(2,0,1)x(0,1,1)7. Validation fits on train; the exploratory test refits on train plus validation. The fitted parameters are then held fixed while the model runs through the target period, so each forecast uses only earlier observations. Dates absent from the data are treated as missing observations.

| Split | Dates | Weekday MAE | Weekday RMSE | ARIMA MAE | ARIMA RMSE | Constant MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 229 | 10.28 | 12.70 | 7.82 | 10.47 | 11.47 |
| Exploratory test | 228 | 9.88 | 12.13 | 7.05 | 9.87 | 11.96 |

ARIMA improves on the weekday baseline in both splits. Against the feature regression the two are close on MAE (7.82 vs 7.94 on validation, 7.05 vs 6.70 on the exploratory test), but ARIMA's exploratory-test RMSE is higher (9.87 vs 8.55), which points to larger occasional misses. ARIMA sees no calendar information, so it can learn about break and term boundaries only from recent visits, and it may lag behind sudden changes there.
