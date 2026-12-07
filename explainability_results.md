# Feature regression explainability

Written by `python3 model.py`; rerun it instead of editing this file by hand.

## Validation

Target days: 229. Feature regression MAE: 7.94 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 12.09 |
| weekday: Tuesday | -2.29 |
| weekday: Wednesday | 5.33 |
| weekday: Thursday | 0.30 |
| weekday: Friday | -1.65 |
| weekday: Saturday | -10.60 |
| weekday: Sunday | -9.24 |
| academic break | -13.10 |
| break type: fall_break | 10.47 |
| break type: summer_break | 4.73 |
| spring term | 2.96 |
| weeks into term | -0.16 |
| last 7 days of term | -6.10 |
| first 7 days of term | 1.01 |
| visits 364 days earlier | -0.08 |
| no record 364 days earlier | -3.02 |
| visits 7 days earlier | 0.15 |
| no record 7 days earlier | 2.79 |
| previous 5-date average | 0.41 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| previous 5-date average | +2.98 | 3.18 | 0.66 | 0.38 |
| academic break | -3.96 | 2.38 | 1.27 | -0.04 |
| weekday: Sunday | -3.06 | 2.19 | 1.27 | 0.04 |
| weekday: Saturday | -3.49 | 2.11 | 0.48 | -0.31 |
| visits 7 days earlier | +1.72 | 1.87 | 0.64 | 0.27 |
| no record 364 days earlier | -1.50 | 1.62 | 0.02 | -0.16 |
| spring term | +1.48 | 1.47 | 0.29 | -0.02 |
| weekday: Wednesday | +1.91 | 1.33 | 0.65 | 0.34 |
| visits 364 days earlier | -0.84 | 0.98 | -0.11 | -0.14 |
| no record 7 days earlier | +1.00 | 0.80 | 0.13 | 0.09 |
| weeks into term | -0.85 | 0.76 | 0.09 | 0.02 |
| last 7 days of term | -1.45 | 0.70 | 0.16 | -0.02 |
| break type: summer_break | +1.25 | 0.69 | 0.12 | -0.05 |
| weekday: Tuesday | -0.84 | 0.59 | 0.03 | -0.07 |
| weekday: Friday | -0.57 | 0.41 | 0.04 | -0.03 |
| break type: fall_break | +1.08 | 0.11 | 0.00 | -0.05 |
| first 7 days of term | +0.22 | 0.10 | 0.03 | 0.03 |
| weekday: Thursday | +0.11 | 0.08 | -0.00 | 0.01 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.

### Plots

![val-shap-beeswarm.png](shap-plots/val-shap-beeswarm.png)
![val-mean-abs-shap.png](shap-plots/val-mean-abs-shap.png)
![val-waterfall-example.png](shap-plots/val-waterfall-example.png)
![val-waterfall-example-2.png](shap-plots/val-waterfall-example-2.png)

## Exploratory test

Target days: 228. Feature regression MAE: 6.70 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 8.35 |
| weekday: Tuesday | 0.11 |
| weekday: Wednesday | 7.93 |
| weekday: Thursday | 1.26 |
| weekday: Friday | 0.17 |
| weekday: Saturday | -6.77 |
| weekday: Sunday | -8.03 |
| academic break | -2.89 |
| break type: fall_break | 0.10 |
| break type: spring_vacation | -12.88 |
| break type: summer_break | -4.81 |
| spring term | 2.31 |
| weeks into term | -0.12 |
| last 7 days of term | -4.99 |
| first 7 days of term | 5.03 |
| competition day | 25.20 |
| visits 364 days earlier | 0.09 |
| no record 364 days earlier | -0.71 |
| visits 7 days earlier | 0.17 |
| no record 7 days earlier | 3.04 |
| previous 5-date average | 0.35 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| previous 5-date average | +2.79 | 2.51 | 0.54 | -0.14 |
| visits 7 days earlier | +2.19 | 2.27 | 1.08 | 0.30 |
| weekday: Wednesday | +2.81 | 1.95 | 0.90 | -0.03 |
| weekday: Sunday | -2.73 | 1.79 | 1.17 | 0.44 |
| weekday: Saturday | -2.17 | 1.42 | 0.48 | 0.13 |
| visits 364 days earlier | +1.05 | 1.30 | 0.39 | 0.20 |
| spring term | +1.15 | 1.15 | 0.25 | 0.08 |
| no record 7 days earlier | +1.13 | 0.89 | 0.13 | 0.13 |
| break type: summer_break | -1.29 | 0.64 | 0.31 | 0.01 |
| last 7 days of term | -1.19 | 0.57 | 0.15 | -0.01 |
| weeks into term | -0.64 | 0.56 | 0.06 | 0.05 |
| first 7 days of term | +1.12 | 0.50 | 0.13 | -0.00 |
| academic break | -0.87 | 0.48 | 0.16 | 0.01 |
| weekday: Thursday | +0.46 | 0.34 | 0.05 | -0.00 |
| no record 364 days earlier | -0.35 | 0.30 | 0.02 | -0.02 |
| competition day | +0.96 | 0.26 | 0.39 | 0.21 |
| break type: spring_vacation | -1.09 | 0.20 | 0.09 | -0.04 |
| weekday: Friday | +0.06 | 0.04 | -0.00 | -0.00 |
| weekday: Tuesday | +0.04 | 0.03 | 0.00 | -0.00 |
| break type: fall_break | +0.01 | 0.00 | 0.00 | 0.00 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.

### Plots

![exp-test-shap-beeswarm.png](shap-plots/exp-test-shap-beeswarm.png)
![exp-test-mean-abs-shap.png](shap-plots/exp-test-mean-abs-shap.png)
![exp-test-waterfall-example.png](shap-plots/exp-test-waterfall-example.png)
![exp-test-waterfall-example-2.png](shap-plots/exp-test-waterfall-example-2.png)
