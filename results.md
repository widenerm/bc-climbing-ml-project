# Results

| Split | Training years | Training open dates | Target | Target open dates |
|---|---|---:|---|---:|
| Validation | 2023–24, 2024–25 | 403 | 2025–26 | 187 |
| Test | 2023–24 to 2025–26 | 590 | Fall 2026 (2026-08-31 to 2026-12-06) | 66 |

## Baseline and feature regression

| Split | Dates | Weekday MAE | Weekday RMSE | Feature MAE | Feature RMSE | Constant MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 187 | 7.57 | 9.79 | 6.10 | 7.91 | 9.91 |
| Test | 66 | 6.53 | 8.57 | 6.23 | 7.85 | 6.15 |

| Dropped feature group | Validation feature MAE | Test feature MAE |
|---|---:|---:|
| Nothing | 6.10 | 6.23 |
| Break features | 6.11 | 6.30 |
| Term features (all four) | 6.43 | 6.48 |
| First 7 days of term only | 6.10 | 6.32 |
| Last 7 days of term only | 6.12 | 6.23 |
| Competition day | 6.36 | 6.49 |
| 7-day lag | 6.28 | 6.60 |
| 364-day lag | 6.14 | 5.82 |
| 5-date average | 6.27 | 6.16 |

## ARIMA

| Split | Chosen order | Dates | Weekday MAE | Weekday RMSE | ARIMA MAE | ARIMA RMSE | Constant MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | ARIMA(2,0,1)x(0,1,1)7 | 187 | 7.57 | 9.79 | 6.37 | 8.63 | 9.91 |
| Test | ARIMA(1,0,1)x(0,1,1)7 | 66 | 6.53 | 8.57 | 6.00 | 7.96 | 6.15 |

## Training with and without 2022–23

| Split | Training data | Training open dates | Weekday MAE | Feature MAE | Constant MAE |
|---|---|---:|---:|---:|---:|
| Validation | Without 2022–23 | 403 | 7.57 | 6.10 | 9.91 |
| Validation | With 2022–23 | 612 | 8.34 | 6.18 | 10.52 |
| Test | Without 2022–23 | 590 | 6.53 | 6.23 | 6.15 |
| Test | With 2022–23 | 799 | 6.02 | 6.01 | 6.16 |
