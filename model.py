#!/usr/bin/env python3
"""Weekday-only linear regression baseline for daily recorded wall visits."""

import csv
from collections import defaultdict
from datetime import date
from math import sqrt
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
COLUMNS = ["date", "academic_year", "recorded_checkins", "academic_break", "break_types"]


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
    dates = [day for day, _ in rows]
    if not rows or dates != sorted(set(dates)):
        raise ValueError(f"Dates in {name}.csv must be unique and ordered")
    return rows


def fit(rows):
    by_weekday = defaultdict(list)
    for day, visits in rows:
        by_weekday[day.weekday()].append(visits)
    if len(by_weekday) != 7:
        raise ValueError("Training rows must include all seven weekdays")
    weekday_means = {day: sum(values) / len(values) for day, values in by_weekday.items()}
    overall_mean = sum(visits for _, visits in rows) / len(rows)
    return weekday_means, overall_mean


def metrics(target, predict):
    errors = [predict(day) - visits for day, visits in target]
    return sum(map(abs, errors)) / len(errors), sqrt(sum(error ** 2 for error in errors) / len(errors))


def evaluate(training, target):
    weekday_means, overall_mean = fit(training)
    weekday_mae, weekday_rmse = metrics(target, lambda day: weekday_means[day.weekday()])
    constant_mae, _ = metrics(target, lambda day: overall_mean)
    return weekday_mae, weekday_rmse, constant_mae


def main():
    train, validation, test = (load(name) for name in ("train", "validation", "test"))
    if not (train[-1][0] < validation[0][0] < validation[-1][0] < test[0][0]):
        raise ValueError("Splits must be chronological and nonoverlapping")
    print("Split                Days  Weekday MAE  Weekday RMSE  Constant MAE")
    for label, training, target in (
        ("Validation", train, validation),
        ("Exploratory test", train + validation, test),
    ):
        mae, rmse, constant_mae = evaluate(training, target)
        print(f"{label:<20} {len(target):>4}  {mae:>11.2f}  {rmse:>12.2f}  {constant_mae:>12.2f}")


if __name__ == "__main__":
    main()
