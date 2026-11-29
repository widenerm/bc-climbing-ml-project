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
