# Feature regression explainability

## Validation

Target days: 229. Feature regression MAE: 8.18 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 13.38 |
| weekday: Tuesday | -2.46 |
| weekday: Wednesday | 5.12 |
| weekday: Thursday | -0.09 |
| weekday: Friday | -2.04 |
| weekday: Saturday | -10.98 |
| weekday: Sunday | -9.47 |
| academic break | -13.27 |
| break type: fall_break | 10.82 |
| break type: summer_break | 4.97 |
| spring term | 3.50 |
| weeks into term | -0.08 |
| last 10 days of term | -8.16 |
| visits 364 days earlier | -0.13 |
| no record 364 days earlier | -4.01 |
| visits 7 days earlier | 0.16 |
| no record 7 days earlier | 2.92 |
| previous 5-date average | 0.35 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| previous 5-date average | +2.59 | 2.76 | 0.50 | 0.36 |
| academic break | -4.01 | 2.41 | 1.31 | -0.03 |
| weekday: Sunday | -3.14 | 2.24 | 1.30 | 0.01 |
| weekday: Saturday | -3.61 | 2.19 | 0.51 | -0.36 |
| no record 364 days earlier | -2.00 | 2.15 | 0.05 | -0.28 |
| visits 7 days earlier | +1.81 | 1.97 | 0.79 | 0.31 |
| spring term | +1.75 | 1.74 | 0.37 | -0.09 |
| visits 364 days earlier | -1.36 | 1.60 | -0.12 | -0.27 |
| last 10 days of term | -2.29 | 1.30 | 0.28 | -0.24 |
| weekday: Wednesday | +1.84 | 1.27 | 0.64 | 0.32 |
| no record 7 days earlier | +1.05 | 0.83 | 0.15 | 0.24 |
| break type: summer_break | +1.32 | 0.73 | 0.09 | -0.08 |
| weekday: Tuesday | -0.90 | 0.64 | 0.03 | -0.10 |
| weekday: Friday | -0.70 | 0.50 | 0.05 | -0.05 |
| weeks into term | -0.40 | 0.35 | 0.02 | 0.06 |
| break type: fall_break | +1.12 | 0.12 | 0.00 | -0.07 |
| weekday: Thursday | -0.03 | 0.02 | 0.00 | -0.00 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.

## Exploratory test

Target days: 228. Feature regression MAE: 6.88 visits.

### Coefficients

| Feature | Coefficient |
|---|---:|
| intercept (Monday, no break) | 10.03 |
| weekday: Tuesday | 0.05 |
| weekday: Wednesday | 7.85 |
| weekday: Thursday | 1.08 |
| weekday: Friday | -0.11 |
| weekday: Saturday | -6.75 |
| weekday: Sunday | -8.15 |
| academic break | -3.48 |
| break type: fall_break | 0.54 |
| break type: spring_vacation | -12.98 |
| break type: summer_break | -5.69 |
| spring term | 2.67 |
| weeks into term | -0.17 |
| last 10 days of term | -4.95 |
| visits 364 days earlier | 0.07 |
| no record 364 days earlier | -1.39 |
| visits 7 days earlier | 0.18 |
| no record 7 days earlier | 4.42 |
| previous 5-date average | 0.32 |

### Explainability (sorted by mean absolute SHAP value)

| Feature | Std. effect | Mean abs SHAP | Perm. +MAE | Drop +MAE |
|---|---:|---:|---:|---:|
| visits 7 days earlier | +2.20 | 2.28 | 1.10 | 0.30 |
| previous 5-date average | +2.51 | 2.26 | 0.39 | -0.14 |
| weekday: Wednesday | +2.78 | 1.94 | 0.91 | -0.02 |
| weekday: Sunday | -2.77 | 1.82 | 1.21 | 0.40 |
| weekday: Saturday | -2.16 | 1.42 | 0.46 | 0.07 |
| spring term | +1.33 | 1.33 | 0.28 | 0.08 |
| no record 7 days earlier | +1.64 | 1.30 | 0.25 | 0.19 |
| visits 364 days earlier | +0.79 | 0.98 | 0.26 | 0.15 |
| last 10 days of term | -1.39 | 0.79 | 0.22 | 0.02 |
| weeks into term | -0.88 | 0.77 | 0.12 | 0.06 |
| break type: summer_break | -1.53 | 0.76 | 0.36 | 0.01 |
| academic break | -1.05 | 0.58 | 0.18 | 0.01 |
| no record 364 days earlier | -0.68 | 0.58 | 0.04 | -0.05 |
| weekday: Thursday | +0.39 | 0.29 | 0.03 | -0.00 |
| break type: spring_vacation | -1.10 | 0.21 | 0.10 | -0.04 |
| weekday: Friday | -0.04 | 0.03 | -0.00 | 0.00 |
| weekday: Tuesday | +0.02 | 0.01 | 0.00 | 0.00 |
| break type: fall_break | +0.05 | 0.00 | 0.00 | 0.00 |

- **Std. effect:** change in predicted visits per +1 standard deviation of the feature.
- **Mean abs SHAP:** average size of the feature's push on a prediction, in visits.
- **Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.
- **Drop +MAE:** how much the target MAE rises when the model is refit without the feature.
