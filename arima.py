"""Pure ARIMA forecast of daily recorded wall visits.

The model sees only the visit series itself: no calendar, break or term features. It
is compared with the weekday-mean and constant baselines on the same splits.
"""

import csv
import warnings
from collections import defaultdict
from datetime import date
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


DATA = Path(__file__).resolve().parent / "data"
COLUMNS = ["date", "academic_year", "recorded_checkins", "academic_break", "break_types"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SEASON = 7  # weekly cycle in daily data
EXTREME_DAYS = 10  # days listed in each of the worst-error and best-error tables
HOLDOUT_DAYS = 90  # the last training days, used only to choose among candidate orders
# Candidate (p, d, q) and seasonal (P, D, Q) orders; the seasonal period is SEASON.
ORDERS = [(p, d, q) for p in range(3) for d in range(2) for q in range(2)]
SEASONAL_ORDERS = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]


def load(name):
    with (DATA / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Unexpected columns in {name}.csv")
        rows = []
        for row in reader:
            day, visits = date.fromisoformat(row["date"]), int(row["recorded_checkins"])
            if visits < 0:
                raise ValueError(f"Negative count on {day}")
            rows.append((day, visits))
    dates = [row[0] for row in rows]
    if not rows or dates != sorted(set(dates)):
        raise ValueError(f"Dates in {name}.csv must be unique and ordered")
    return rows


def fit_baselines(rows):
    by_weekday = defaultdict(list)
    for day, visits in rows:
        by_weekday[day.weekday()].append(visits)
    if len(by_weekday) != 7:
        raise ValueError("Training rows must include all seven weekdays")
    weekday_means = {day: sum(values) / len(values) for day, values in by_weekday.items()}
    return weekday_means, sum(row[1] for row in rows) / len(rows)


def metrics(target, predict):
    errors = [predict(row) - row[1] for row in target]
    return sum(map(abs, errors)) / len(errors), sqrt(sum(error ** 2 for error in errors) / len(errors))


def fit_arima(series, order, seasonal):
    """Fit one candidate. A constant is allowed only when nothing is differenced."""
    trend = "c" if order[1] == 0 and seasonal[1] == 0 else "n"
    return SARIMAX(series, order=order, seasonal_order=(*seasonal, SEASON), trend=trend).fit(disp=False)


def arima_forecast(training, target):
    """One-day-ahead ARIMA forecasts for the target dates.

    The order is chosen on a holdout: each candidate is fitted on the training dates
    before the last HOLDOUT_DAYS and scored by one-step-ahead MAE on those days. The
    winner is refitted on all training dates, then its parameters are held fixed while
    the model is run through training and target together, so the forecast for a date
    uses only earlier observations. Dates missing from the data become missing
    observations, which the state-space model handles.
    """
    rows = training + target
    dates = pd.DatetimeIndex([row[0] for row in rows])
    series = pd.Series([float(row[1]) for row in rows], index=dates).reindex(
        pd.date_range(dates[0], dates[-1], freq="D")
    )
    train_end = pd.Timestamp(training[-1][0])
    cut = train_end - pd.Timedelta(days=HOLDOUT_DAYS)
    training_series = series.loc[:train_end]
    holdout = training_series.loc[cut + pd.Timedelta(days=1):].dropna()
    if len(holdout) == 0 or training_series.loc[:cut].count() < 4 * SEASON:
        raise ValueError(f"Training data is too short for a {HOLDOUT_DAYS}-day holdout")

    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in ORDERS:
            for seasonal in SEASONAL_ORDERS:
                try:
                    candidate = fit_arima(training_series.loc[:cut], order, seasonal)
                    predictions = candidate.apply(training_series).fittedvalues
                except (ValueError, np.linalg.LinAlgError):
                    continue
                score = float(np.abs(predictions.loc[holdout.index] - holdout).mean())
                if np.isfinite(score) and (best is None or score < best[0]):
                    best = (score, order, seasonal)
        if best is None:
            raise ValueError("No ARIMA order could be fitted")
        _, order, seasonal = best
        final = fit_arima(training_series, order, seasonal)
        predictions = final.apply(series).fittedvalues
    forecasts = {row[0]: float(predictions.loc[pd.Timestamp(row[0])]) for row in target}
    return (order, seasonal), final.params, forecasts


def print_extremes(label, target, forecasts, weekday_means, count=EXTREME_DAYS):
    """List the days ARIMA missed by the most and the days it predicted best, with the
    weekday baseline alongside. Errors are predicted minus actual, so a positive error
    is an over-forecast."""
    rows = []
    for day, actual in target:
        baseline = weekday_means[day.weekday()]
        rows.append((day, actual, forecasts[day], forecasts[day] - actual, baseline, baseline - actual))
    for title, ordered in (
        ("Worst", sorted(rows, key=lambda r: -abs(r[3]))),
        ("Best", sorted(rows, key=lambda r: abs(r[3]))),
    ):
        print(f"\n{title} days, ARIMA ({label.lower()} fit); error = predicted minus actual")
        print(f"  {'Date':<11} {'Weekday':<10} {'Actual':>6} {'ARIMA':>8} {'Error':>7} {'Weekday':>8} {'Error':>7}")
        for day, actual, forecast, error, baseline, baseline_error in ordered[:count]:
            print(f"  {day!s:<11} {DAY_NAMES[day.weekday()]:<10} {actual:>6} {forecast:>8.1f} {error:>+7.1f}"
                  f" {baseline:>8.1f} {baseline_error:>+7.1f}")


def label_order(order, seasonal):
    return f"ARIMA{order}x{seasonal}{SEASON}"


def main():
    train, validation, test = (load(name) for name in ("train", "validation", "test"))
    if not (train[-1][0] < validation[0][0] < validation[-1][0] < test[0][0]):
        raise ValueError("Splits must be chronological and nonoverlapping")
    print("Split                Days  Weekday MAE  Weekday RMSE  Constant MAE  ARIMA MAE  ARIMA RMSE")
    fits = []
    for label, training, target in (
        ("Validation", train, validation),
        ("Exploratory test", train + validation, test),
    ):
        weekday_means, overall_mean = fit_baselines(training)
        weekday_mae, weekday_rmse = metrics(target, lambda row: weekday_means[row[0].weekday()])
        constant_mae, _ = metrics(target, lambda row: overall_mean)
        orders, params, forecasts = arima_forecast(training, target)
        arima_mae, arima_rmse = metrics(target, lambda row: forecasts[row[0]])
        fits.append((label, orders, params, target, forecasts, weekday_means))
        scores = (weekday_mae, weekday_rmse, constant_mae, arima_mae, arima_rmse)
        print(f"{label:<20} {len(target):>4}" + "".join(
            f"  {score:>{width}.2f}" for score, width in zip(scores, (11, 12, 12, 9, 10))
        ))
    for label, orders, params, target, forecasts, weekday_means in fits:
        print(f"\n{label_order(*orders)} parameters ({label.lower()} fit)")
        for name, value in params.items():
            print(f"  {name:<12} {value:>10.4f}")
        print_extremes(label, target, forecasts, weekday_means)


if __name__ == "__main__":
    main()