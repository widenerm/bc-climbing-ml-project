# Report experiments

Written by `python3 report/experiments.py`. Errors are in visits per open day. Intervals are 95% paired-bootstrap intervals (5000 resamples of the target days, seed 0).

## Main comparison

| Split | Model | MAE | RMSE | Mean error | MAE minus day of week | MAE minus feature regression |
|---|---:|---:|---:|---:|---:|---:|
| Validation | Constant (training mean) | 9.91 | 12.20 | -3.21 | +2.34 [+1.65, +3.05] | +3.81 [+2.85, +4.77] |
| Validation | Day of week | 7.57 | 9.79 | -2.55 |  | +1.47 [+0.77, +2.18] |
| Validation | Seasonal ARIMA | 6.37 | 8.63 | +0.55 | -1.20 [-1.88, -0.50] | +0.27 [-0.36, +0.95] |
| Validation | Feature regression | 6.10 | 7.91 | +0.43 | -1.47 [-2.18, -0.77] |  |
| Test | Constant (training mean) | 6.15 | 7.95 | +0.41 | -0.38 [-1.30, +0.47] | -0.07 [-1.17, +1.00] |
| Test | Day of week | 6.53 | 8.57 | +3.02 |  | +0.30 [-0.56, +1.22] |
| Test | Seasonal ARIMA | 6.00 | 7.96 | +1.00 | -0.53 [-1.47, +0.41] | -0.22 [-1.12, +0.82] |
| Test | Feature regression | 6.23 | 7.85 | +3.08 | -0.30 [-1.22, +0.56] |  |

ARIMA orders: validation ((2, 0, 1), (0, 1, 1)), test ((1, 0, 1), (0, 1, 1)).

Validation without its 2 competition days (185 days): Constant (training mean) MAE 9.77, Day of week MAE 7.35, Seasonal ARIMA MAE 6.11, Feature regression MAE 6.13; ARIMA minus regression -0.02 [-0.55, +0.53].

Visits on open days: train 8577, validation 4581, test 1445.

## Feature-group ablation (refit without the group)

| Dropped group | Validation MAE | Change [95% CI] | Test MAE (descriptive) |
|---|---:|---:|---:|
| Nothing (full model) | 6.10 |  | 6.23 |
| Break features | 6.11 | +0.00 [-0.07, +0.06] | 6.30 |
| Term features (all four) | 6.43 | +0.32 [+0.01, +0.63] | 6.48 |
| First week of term only | 6.10 | -0.00 [-0.21, +0.20] | 6.32 |
| Last week of term only | 6.12 | +0.01 [-0.02, +0.05] | 6.23 |
| Competition day | 6.36 | +0.26 [-0.00, +0.64] | 6.49 |
| 7-day lag (value and flag) | 6.28 | +0.18 [+0.00, +0.35] | 6.60 |
| 364-day lag (value and flag) | 6.14 | +0.03 [-0.24, +0.31] | 5.82 |
| 5-day average | 6.27 | +0.17 [+0.01, +0.33] | 6.16 |

## More flexible models on the same features (validation only)

| Model | Validation MAE | Validation RMSE | Minus OLS [95% CI] | Inner MAE (2023-24 to 2024-25) |
|---|---:|---:|---:|---:|
| Feature regression (OLS) | 6.10 | 7.91 |  |  |
| OLS + weekday interactions | 6.22 | 7.99 | +0.12 [-0.16, +0.39] |  |
| Poisson regression (log link) | 6.12 | 7.93 | +0.02 [-0.17, +0.20] |  |
| Random forest (default settings) | 6.53 | 8.50 | +0.43 [-0.08, +0.98] |  |
| Gradient boosting (default settings) | 6.73 | 8.52 | +0.62 [+0.05, +1.21] |  |
| Gradient boosting (tuned) | 6.52 | 8.32 | +0.42 [-0.04, +0.92] | 7.75 (48 settings; best {'max_depth': 2, 'learning_rate': 0.03, 'max_iter': 300, 'min_samples_leaf': 10, 'l2_regularization': 1.0}) |
| Random forest (tuned) | 6.69 | 8.60 | +0.59 [+0.07, +1.14] | 7.54 (24 settings; best {'min_samples_leaf': 2, 'max_features': 1.0, 'max_depth': 6}) |

OLS inner MAE (fit 2023-24, score 2024-25): 7.93. Training rows: 398; features: 17.

## Where the models fail

### Validation: MAE (mean signed error) by group

| Group | Days | Mean visits | Day of week | Seasonal ARIMA | Feature regression |
|---|---:|---:|---:|---:|---:|
| Monday | 27 | 25.9 | 7.00 (-4.5) | 6.33 (-0.2) | 5.47 (-2.6) |
| Tuesday | 32 | 25.0 | 6.93 (-3.6) | 5.38 (+1.3) | 5.15 (-0.5) |
| Wednesday | 31 | 35.4 | 7.17 (-2.7) | 6.19 (+1.0) | 5.66 (+1.7) |
| Thursday | 30 | 25.6 | 7.52 (-3.3) | 6.21 (+0.7) | 5.93 (-0.6) |
| Friday | 30 | 24.4 | 9.21 (-2.3) | 7.44 (-1.0) | 8.35 (+0.1) |
| Saturday | 20 | 19.0 | 10.16 (-2.6) | 9.86 (+0.9) | 7.08 (+2.2) |
| Sunday | 17 | 6.2 | 4.62 (+3.8) | 2.92 (+1.7) | 4.93 (+4.9) |
| Weekdays (Mon-Fri) | 150 | 27.3 | 7.56 (-3.3) | 6.30 (+0.4) | 6.11 (-0.3) |
| Weekends | 37 | 13.1 | 7.61 (+0.3) | 6.67 (+1.2) | 6.09 (+3.4) |
| First week of term | 12 | 30.7 | 9.94 (-8.5) | 10.43 (-2.6) | 10.21 (+3.9) |
| Rest of term | 166 | 24.7 | 7.41 (-2.7) | 6.20 (+0.7) | 5.98 (+0.1) |
| Last week of term | 9 | 12.4 | 7.38 (+7.4) | 4.16 (+1.5) | 3.00 (+2.8) |
| Open days with 0-1 visits | 7 | 0.3 | 13.30 (+13.3) | 11.12 (+11.1) | 13.47 (+13.5) |
| Competition days | 2 | 44.5 | 28.10 (-28.1) | 30.14 (-30.1) | 3.76 (-3.8) |

### Validation: largest feature-regression errors (predicted minus actual)

| Date | Weekday | Actual | Regression | Error | ARIMA | Day of week |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02-13 | Friday | 49 | 24.4 | -24.6 | 26.3 | 22.1 |
| 2025-10-03 | Friday | 0 | 23.9 | +23.9 | 18.4 | 22.1 |
| 2025-11-19 | Wednesday | 14 | 34.2 | +20.2 | 33.1 | 32.7 |
| 2026-01-18 | Sunday | 5 | 23.3 | +18.3 | 12.4 | 10.1 |
| 2025-09-13 | Saturday | 0 | 17.4 | +17.4 | 23.3 | 16.4 |
| 2025-09-09 | Tuesday | 43 | 25.7 | -17.3 | 27.1 | 21.4 |
| 2026-03-27 | Friday | 44 | 27.0 | -17.0 | 33.4 | 22.1 |
| 2026-01-15 | Thursday | 20 | 36.7 | +16.7 | 30.4 | 22.2 |
| 2025-10-25 | Saturday | 1 | 17.6 | +16.6 | 14.6 | 16.4 |
| 2026-01-28 | Wednesday | 25 | 40.9 | +15.9 | 42.3 | 32.7 |

Top 10 days carry 16% of total absolute error; median absolute error 5.02.

### Test: MAE (mean signed error) by group

| Group | Days | Mean visits | Day of week | Seasonal ARIMA | Feature regression |
|---|---:|---:|---:|---:|---:|
| Monday | 13 | 22.4 | 4.94 (+0.4) | 5.61 (+0.1) | 4.83 (-0.0) |
| Tuesday | 14 | 19.9 | 6.90 (+2.8) | 6.24 (+2.8) | 6.33 (+2.9) |
| Wednesday | 13 | 26.8 | 7.48 (+6.7) | 4.64 (+3.5) | 7.08 (+6.9) |
| Thursday | 13 | 16.7 | 6.64 (+6.6) | 5.56 (+1.5) | 6.89 (+6.0) |
| Friday | 12 | 22.8 | 5.67 (+0.0) | 6.50 (-1.2) | 6.31 (-0.6) |
| Saturday | 1 | 36.0 | 18.78 (-18.8) | 25.31 (-25.3) | 2.39 (+2.4) |
| Weekdays (Mon-Fri) | 65 | 21.7 | 6.34 (+3.4) | 5.71 (+1.4) | 6.29 (+3.1) |
| Weekends | 1 | 36.0 | 18.78 (-18.8) | 25.31 (-25.3) | 2.39 (+2.4) |
| First week of term | 5 | 31.6 | 9.09 (-6.6) | 11.27 (-0.3) | 9.88 (+0.2) |
| Rest of term | 61 | 21.1 | 6.32 (+3.8) | 5.57 (+1.1) | 5.93 (+3.3) |
| Competition days | 1 | 36.0 | 18.78 (-18.8) | 25.31 (-25.3) | 2.39 (+2.4) |

### Test: largest feature-regression errors (predicted minus actual)

| Date | Weekday | Actual | Regression | Error | ARIMA | Day of week |
|---|---:|---:|---:|---:|---:|---:|
| 2026-10-23 | Friday | 40 | 21.3 | -18.7 | 18.5 | 22.9 |
| 2026-11-12 | Thursday | 3 | 20.3 | +17.3 | 14.2 | 23.3 |
| 2026-11-11 | Wednesday | 15 | 31.2 | +16.2 | 26.5 | 33.6 |
| 2026-10-21 | Wednesday | 18 | 34.0 | +16.0 | 30.6 | 33.6 |
| 2026-09-03 | Thursday | 17 | 32.1 | +15.1 | 31.5 | 23.3 |
| 2026-11-24 | Tuesday | 6 | 20.8 | +14.8 | 20.3 | 22.6 |
| 2026-09-01 | Tuesday | 44 | 29.4 | -14.6 | 28.4 | 22.6 |
| 2026-11-10 | Tuesday | 7 | 21.6 | +14.6 | 21.7 | 22.6 |
| 2026-09-11 | Friday | 10 | 23.2 | +13.2 | 23.9 | 22.9 |
| 2026-09-09 | Wednesday | 26 | 39.0 | +13.0 | 36.0 | 33.6 |

Top 10 days carry 37% of total absolute error; median absolute error 5.06.

### Level shift across splits (open Mon-Fri days)

| Split | Open weekdays | Mean visits | Open weekend days |
|---|---:|---:|---:|
| Train | 305 | 24.0 | 98 |
| Validation | 150 | 27.3 | 37 |
| Test | 65 | 21.7 | 1 |

| Term | Open weekdays | Mean weekday visits | Wednesday minus other weekdays |
|---|---:|---:|---:|
| 2023-08-28 to 2023-12-20 | 78 | 22.7 | +9.3 |
| 2024-01-16 to 2024-05-14 | 77 | 21.0 | +6.5 |
| 2024-08-26 to 2024-12-19 | 73 | 24.7 | +15.9 |
| 2025-01-13 to 2025-05-13 | 77 | 27.6 | +12.0 |
| 2025-08-25 to 2025-12-18 | 75 | 24.6 | +12.2 |
| 2026-01-12 to 2026-05-12 | 75 | 30.0 | +8.1 |
| 2026-08-31 to 2026-12-21 | 65 | 21.7 | +6.5 |

### Test bias of the feature regression, by feature (mean SHAP value over test days)

| Part | Visits |
|---|---:|
| Mean training prediction minus mean test count | +0.28 |
| weekday: Sunday | +1.43 |
| visits 364 days earlier | +1.13 |
| spring term | -0.83 |
| weekday: Saturday | +0.57 |
| weeks into term | +0.43 |
| weekday: Wednesday | +0.31 |
| competition day | +0.27 |
| previous 5-date average | -0.21 |
| visits 7 days earlier | -0.18 |
| no record 364 days earlier | -0.15 |
| first 7 days of term | +0.13 |
| no record 7 days earlier | -0.08 |
| last 7 days of term | +0.05 |
| weekday: Tuesday | -0.03 |
| weekday: Friday | -0.02 |
| academic break | -0.01 |
| weekday: Thursday | -0.01 |
| Total (mean forecast minus mean actual) | +3.08 |

