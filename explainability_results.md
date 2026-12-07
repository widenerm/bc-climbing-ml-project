# Feature regression explainability

Written by `python3 model.py`; rerun it instead of editing this file by hand.

## Validation

Target days: 187. Feature regression MAE: 6.10 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 12.67 |
| weekday: Tuesday | 0.07 |
| weekday: Wednesday | 9.10 |
| weekday: Thursday | 0.46 |
| weekday: Friday | 0.06 |
| weekday: Saturday | -4.36 |
| weekday: Sunday | -9.62 |
| academic break | -6.01 |
| spring term | 0.60 |
| weeks into term | -0.17 |
| last 7 days of term | -1.18 |
| first 7 days of term | 8.13 |
| competition day | 23.43 |
| visits 364 days earlier | 0.14 |
| no record 364 days earlier | 0.54 |
| visits 7 days earlier | 0.17 |
| no record 7 days earlier | 3.02 |
| previous 5-date average | 0.21 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| weekday: Wednesday | +3.28 | 2.44 | 1.07 | 0.04 |
| visits 364 days earlier | +1.63 | 2.19 | 0.34 | 0.07 |
| visits 7 days earlier | +2.12 | 2.08 | 0.88 | 0.18 |
| weekday: Sunday | -3.32 | 1.96 | 1.16 | 0.69 |
| previous 5-date average | +1.16 | 1.20 | 0.31 | 0.17 |
| no record 7 days earlier | +1.14 | 0.96 | 0.14 | 0.13 |
| first 7 days of term | +1.73 | 0.86 | 0.20 | -0.00 |
| weekday: Saturday | -1.35 | 0.84 | 0.23 | 0.21 |
| weeks into term | -0.83 | 0.75 | 0.22 | 0.12 |
| competition day | +1.17 | 0.31 | 0.45 | 0.26 |
| spring term | +0.30 | 0.30 | 0.04 | 0.03 |
| no record 364 days earlier | +0.27 | 0.29 | 0.01 | 0.00 |
| academic break | -0.79 | 0.14 | -0.02 | 0.00 |
| weekday: Thursday | +0.17 | 0.12 | 0.03 | 0.00 |
| last 7 days of term | -0.27 | 0.12 | 0.04 | 0.01 |
| weekday: Tuesday | +0.03 | 0.02 | 0.00 | -0.00 |
| weekday: Friday | +0.02 | 0.01 | -0.00 | -0.00 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.

### Plots

![val-shap-beeswarm.png](shap-plots/val-shap-beeswarm.png)
![val-mean-abs-shap.png](shap-plots/val-mean-abs-shap.png)
![val-waterfall-example.png](shap-plots/val-waterfall-example.png)
![val-waterfall-example-2.png](shap-plots/val-waterfall-example-2.png)

## Test

Target days: 66. Feature regression MAE: 6.23 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 13.72 |
| weekday: Tuesday | -0.54 |
| weekday: Wednesday | 7.71 |
| weekday: Thursday | -0.13 |
| weekday: Friday | -0.77 |
| weekday: Saturday | -6.17 |
| weekday: Sunday | -11.60 |
| academic break | -5.42 |
| spring term | 1.56 |
| weeks into term | -0.27 |
| last 7 days of term | -0.94 |
| first 7 days of term | 5.86 |
| competition day | 26.90 |
| visits 364 days earlier | 0.12 |
| no record 364 days earlier | 0.47 |
| visits 7 days earlier | 0.19 |
| no record 7 days earlier | 3.65 |
| previous 5-date average | 0.21 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| weekday: Wednesday | +2.81 | 2.25 | 0.38 | -0.12 |
| visits 7 days earlier | +2.48 | 1.55 | -0.34 | 0.37 |
| visits 364 days earlier | +1.60 | 1.44 | -0.13 | -0.16 |
| weekday: Sunday | -3.81 | 1.43 | 0.00 | 0.09 |
| no record 7 days earlier | +1.43 | 1.07 | 0.43 | 0.28 |
| weeks into term | -1.34 | 0.98 | -0.05 | -0.19 |
| spring term | +0.78 | 0.83 | 0.00 | 0.36 |
| weekday: Saturday | -1.91 | 0.74 | 0.10 | -0.00 |
| first 7 days of term | +1.31 | 0.71 | 0.33 | 0.09 |
| previous 5-date average | +1.25 | 0.64 | -0.22 | -0.06 |
| competition day | +1.92 | 0.54 | 0.71 | 0.27 |
| weekday: Friday | -0.27 | 0.21 | -0.06 | -0.02 |
| no record 364 days earlier | +0.23 | 0.19 | 0.01 | -0.00 |
| weekday: Tuesday | -0.20 | 0.17 | 0.01 | 0.02 |
| academic break | -0.63 | 0.15 | 0.06 | 0.07 |
| last 7 days of term | -0.21 | 0.05 | 0.00 | 0.01 |
| weekday: Thursday | -0.05 | 0.04 | 0.00 | 0.00 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.

### Plots

![test-shap-beeswarm.png](shap-plots/test-shap-beeswarm.png)
![test-mean-abs-shap.png](shap-plots/test-mean-abs-shap.png)
![test-waterfall-example.png](shap-plots/test-waterfall-example.png)
![test-waterfall-example-2.png](shap-plots/test-waterfall-example-2.png)
