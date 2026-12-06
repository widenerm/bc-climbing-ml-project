"""Weekday baseline and a feature regression for daily recorded wall visits,
with per-feature explanations of the regression: SHAP plots, standardized effects,
permutation importance and drop-feature refits."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from math import sqrt
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import shap


DATA = Path(__file__).resolve().parent / "data"
REPORT = Path(__file__).resolve().parent / "explainability_results.md"
COLUMNS = ["date", "academic_year", "recorded_checkins", "academic_break", "break_types"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LAG_DAYS = 364  # 52 weeks earlier: the same weekday at about the same point last year
WEEK_LAG_DAYS = 7  # the same weekday one week earlier
ROLLING_DAYS = 5  # previous recorded dates averaged; removed dates are skipped
MIN_BREAK_DAYS = 5  # a break type gets its own feature only with this many training dates
FINALS_DAYS = 7  # the last days of each term, approximating the exam period
LOCAL_EXAMPLES = 2  # number of worst-predicted dates explained one by one
PERMUTATION_REPEATS = 30  # shuffles per feature in permutation importance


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
            if row["academic_break"] not in ("0", "1"):
                raise ValueError(f"Break flag on {day} must be 0 or 1")
            rows.append((day, visits, row["academic_break"] == "1", row["break_types"]))
    dates = [row[0] for row in rows]
    if not rows or dates != sorted(set(dates)):
        raise ValueError(f"Dates in {name}.csv must be unique and ordered")
    return rows


def load_terms():
    """Read term dates as (start, end) pairs; dates outside every term are between terms."""
    with (DATA / "terms.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["term", "start", "end"]:
            raise ValueError("Unexpected columns in terms.csv")
        terms = [(date.fromisoformat(row["start"]), date.fromisoformat(row["end"])) for row in reader]
    if not terms or any(start > end for start, end in terms) or any(
        previous[1] >= current[0] for previous, current in zip(terms, terms[1:])
    ):
        raise ValueError("Terms in terms.csv must be ordered and nonoverlapping")
    return terms


def history(rows, terms):
    """Map each date to calendar features and past-only visit features."""
    visits_by_day = {day: visits for day, visits, *_ in rows}
    features = {}
    for index, (day, *_) in enumerate(rows):
        recent = [visits for _, visits, *_ in rows[max(0, index - ROLLING_DAYS):index]]
        term = next(((start, end) for start, end in terms if start <= day <= end), None)
        features[day] = {
            "lag": visits_by_day.get(day - timedelta(days=LAG_DAYS)),
            "week_lag": visits_by_day.get(day - timedelta(days=WEEK_LAG_DAYS)),
            "rolling": sum(recent) / len(recent) if len(recent) == ROLLING_DAYS else None,
            "spring": term is not None and term[0].month < 6,
            "term_weeks": 0.0 if term is None else (day - term[0]).days / 7,
            "finals": term is not None and (term[1] - day).days < FINALS_DAYS,
        }
    return features


def design(row, features, break_types):
    day, _, on_break, break_type = row
    known = features[day]
    lag, week_lag = known["lag"], known["week_lag"]
    return {
        "intercept (Monday, no break)": 1.0,
        **{f"weekday: {DAY_NAMES[weekday]}": float(day.weekday() == weekday) for weekday in range(1, 7)},
        "academic break": float(on_break),
        **{f"break type: {kind}": float(break_type == kind) for kind in break_types},
        "spring term": float(known["spring"]),
        "weeks into term": known["term_weeks"],
        f"last {FINALS_DAYS} days of term": float(known["finals"]),
        f"visits {LAG_DAYS} days earlier": 0.0 if lag is None else lag,
        f"no record {LAG_DAYS} days earlier": float(lag is None),
        f"visits {WEEK_LAG_DAYS} days earlier": 0.0 if week_lag is None else week_lag,
        f"no record {WEEK_LAG_DAYS} days earlier": float(week_lag is None),
        f"previous {ROLLING_DAYS}-date average": known["rolling"],
    }


def solve(matrix, vector):
    """Solve a small linear system by Gaussian elimination with partial pivoting."""
    size = len(vector)
    rows = [list(matrix[i]) + [vector[i]] for i in range(size)]
    tolerance = 1e-10 * max(abs(matrix[i][i]) for i in range(size))
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if abs(rows[pivot][column]) <= tolerance:
            raise ValueError("Features are collinear, so the regression has no unique fit")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(column + 1, size):
            factor = rows[r][column] / rows[column][column]
            for c in range(column, size + 1):
                rows[r][c] -= factor * rows[column][c]
    solution = [0.0] * size
    for r in reversed(range(size)):
        known = sum(rows[r][c] * solution[c] for c in range(r + 1, size))
        solution[r] = (rows[r][size] - known) / rows[r][r]
    return solution


@dataclass
class Model:
    """A fitted regression: feature names, coefficients and the training design matrix."""
    names: list  # feature names, excluding the intercept
    intercept: float
    coefficients: "np.ndarray"  # one per name
    background: "np.ndarray"  # training design matrix without the intercept column
    build: Callable  # rows -> design matrix without the intercept column

    def predict_matrix(self, matrix):
        return self.intercept + matrix @ self.coefficients

    def predict(self, row):
        return float(self.predict_matrix(self.build([row]))[0])


def fit_regression(training, features, drop=frozenset()):
    """Ordinary least squares on the design features.

    `drop` names features to leave out; it supports the drop-feature report. Training
    rows are chosen before dropping, so every variant fits the same dates.
    """
    counts = Counter(break_type for _, _, on_break, break_type in training if on_break)
    break_types = sorted(kind for kind, count in counts.items() if count >= MIN_BREAK_DAYS)
    usable = [row for row in training if features[row[0]]["rolling"] is not None]
    all_names = list(design(usable[0], features, break_types))
    # The intercept is the first design column and is always kept. SHAP takes it
    # separately, so the explained matrix leaves it out.
    keep = [0] + [i for i, name in enumerate(all_names) if i and name not in drop]
    names = [all_names[i] for i in keep]

    def vectors(rows):
        return [[values[i] for i in keep] for values in (list(design(r, features, break_types).values()) for r in rows)]

    matrix = vectors(usable)
    targets = [row[1] for row in usable]
    size = len(names)
    gram = [[sum(x[i] * x[j] for x in matrix) for j in range(size)] for i in range(size)]
    moments = [sum(x[i] * y for x, y in zip(matrix, targets)) for i in range(size)]
    coefficients = solve(gram, moments)

    def build(rows):
        return np.array(vectors(rows))[:, 1:]

    return Model(names[1:], coefficients[0], np.array(coefficients[1:]), build(usable), build)


def fit(rows):
    by_weekday = defaultdict(list)
    for day, visits, *_ in rows:
        by_weekday[day.weekday()].append(visits)
    if len(by_weekday) != 7:
        raise ValueError("Training rows must include all seven weekdays")
    weekday_means = {day: sum(values) / len(values) for day, values in by_weekday.items()}
    overall_mean = sum(row[1] for row in rows) / len(rows)
    return weekday_means, overall_mean


def metrics(target, predict):
    errors = [predict(row) - row[1] for row in target]
    return sum(map(abs, errors)) / len(errors), sqrt(sum(error ** 2 for error in errors) / len(errors))


def evaluate(training, target, features):
    weekday_means, overall_mean = fit(training)
    weekday_mae, weekday_rmse = metrics(target, lambda row: weekday_means[row[0].weekday()])
    constant_mae, _ = metrics(target, lambda row: overall_mean)
    model = fit_regression(training, features)
    feature_mae, feature_rmse = metrics(target, model.predict)
    return (weekday_mae, weekday_rmse, feature_mae, feature_rmse, constant_mae), model


# ---------------------------------------------------------------- adding explainability

def standardized_effects(model):
    """Coefficient times training standard deviation: the change in predicted visits
    for a one-standard-deviation increase, which makes features on different scales
    comparable (raw coefficients are not)."""
    return model.coefficients * model.background.std(axis=0)


def shap_explanation(model, target):
    """SHAP values on the target rows, one column per feature.

    LinearExplainer takes the (coefficients, intercept) pair directly, so each value
    is the exact Shapley value coefficient * (x - background mean) in visits. The
    background is every usable training row: shap's Independent masker keeps only
    100 sampled rows by default, so max_samples is set to the full row count.
    """
    masker = shap.maskers.Independent(model.background, max_samples=len(model.background))
    explainer = shap.LinearExplainer((model.coefficients, model.intercept), masker)
    baseline = float(np.ravel(explainer.expected_value)[0])
    full_baseline = float(model.predict_matrix(model.background).mean())
    if not np.isclose(baseline, full_baseline):
        raise ValueError(
            f"SHAP baseline {baseline:.4f} differs from the mean prediction over all "
            f"{len(model.background)} training rows ({full_baseline:.4f}); the background was sampled"
        )
    data = model.build(target)
    return shap.Explanation(
        values=explainer.shap_values(data),
        base_values=np.full(len(target), baseline),
        data=data,
        feature_names=model.names,
    )


def permutation_importance(model, target, repeats=PERMUTATION_REPEATS, seed=0):
    """Increase in MAE on the target rows when one feature's values are shuffled across
    dates. Needs no refit: it measures how much the fitted model leans on the feature."""
    rng = np.random.default_rng(seed)
    matrix = model.build(target)
    actual = np.array([row[1] for row in target])

    def mae(values):
        return np.abs(model.predict_matrix(values) - actual).mean()

    base = mae(matrix)
    increases = np.zeros(len(model.names))
    for column in range(len(model.names)):
        for _ in range(repeats):
            shuffled = matrix.copy()
            shuffled[:, column] = matrix[rng.permutation(len(matrix)), column]
            increases[column] += (mae(shuffled) - base) / repeats
    return increases


def drop_feature_importance(training, target, features, full_mae):
    """Refit without each feature and report the change in target MAE. Unlike
    permutation importance, the other features get to compensate. Dropping a dummy
    merges its category into the reference category (Monday, no break type)."""
    names = fit_regression(training, features).names
    return np.array([
        metrics(target, fit_regression(training, features, drop=frozenset({name})).predict)[0] - full_mae
        for name in names
    ])


TABLE_HEADER = ["Feature", "Std. effect", "Mean abs SHAP", "Perm. +MAE", "Drop +MAE"]
TABLE_NOTES = [
    "**Std. effect:** change in predicted visits per +1 standard deviation of the feature.",
    "**Mean abs SHAP:** average size of the feature's push on a prediction, in visits.",
    "**Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.",
    "**Drop +MAE:** how much the target MAE rises when the model is refit without the feature.",
]


def explanation_rows(training, target, features, model, explanation, full_mae):
    """One row per feature (name plus the four importance numbers), sorted by mean absolute SHAP value."""
    effects = standardized_effects(model)
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    permutation = permutation_importance(model, target)
    dropped = drop_feature_importance(training, target, features, full_mae)
    order = np.argsort(-mean_abs_shap)
    return [
        (model.names[i], effects[i], mean_abs_shap[i], permutation[i], dropped[i]) for i in order
    ]


def print_tables(label, target, full_mae, rows):
    print(f"\n=== Explanations ({label.lower()} fit, {len(target)} target days, MAE {full_mae:.2f} visits) ===")
    print(f"  {'Feature':<34} {'Std. effect':>11} {'Mean |SHAP|':>11} {'Perm. +MAE':>10} {'Drop +MAE':>10}")
    for name, effect, shap_size, permuted, dropped in rows:
        print(f"  {name:<34} {effect:>+11.2f} {shap_size:>11.2f} {permuted:>10.2f} {dropped:>10.2f}")
    for note in TABLE_NOTES:
        print("  " + note.replace("**", ""))


def write_report(path, results):
    """Write each fit's coefficients and explainability table to a markdown file."""
    lines = ["# Feature regression explainability", ""]
    for label, target_days, mae, model, rows in results:
        lines += [f"## {label}", "", f"Target days: {target_days}. Feature regression MAE: {mae:.2f} visits.", ""]
        lines += ["### Coefficients", "", "| Feature | Coefficient |", "|---|---:|"]
        lines.append(f"| intercept (Monday, no break) | {model.intercept:.2f} |")
        lines += [f"| {name} | {coefficient:.2f} |" for name, coefficient in zip(model.names, model.coefficients)]
        lines += ["", "### Explainability (sorted by mean absolute SHAP value)", ""]
        lines += ["| " + " | ".join(TABLE_HEADER) + " |", "|---|---:|---:|---:|---:|"]
        lines += [
            f"| {name} | {effect:+.2f} | {shap_size:.2f} | {permuted:.2f} | {dropped:.2f} |"
            for name, effect, shap_size, permuted, dropped in rows
        ]
        lines += [""] + [f"- {note}" for note in TABLE_NOTES] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def finish(title, width=11, features=17):
    """Title, resize and display the current SHAP figure."""
    plt.gcf().set_size_inches(width, 0.4 * features + 2)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def show_plots(label, target, model, explanation):
    """Display a beeswarm, a bar chart and waterfalls for the worst-predicted dates."""
    count = len(model.names)
    shap.plots.beeswarm(explanation, max_display=count, show=False)
    finish(f"SHAP values by feature ({label.lower()} fit)", features=count)
    shap.plots.bar(explanation, max_display=count, show=False)
    finish(f"Mean |SHAP| by feature ({label.lower()} fit)", features=count)
    errors = [model.predict(row) - row[1] for row in target]
    for index in sorted(range(len(target)), key=lambda i: -abs(errors[i]))[:LOCAL_EXAMPLES]:
        day, actual, *_ = target[index]
        shap.plots.waterfall(explanation[index], max_display=12, show=False)
        finish(f"{day} ({DAY_NAMES[day.weekday()]}): actual {actual}, predicted {actual + errors[index]:.1f}",
               features=12)


def main():
    train, validation, test = (load(name) for name in ("train", "validation", "test"))
    if not (train[-1][0] < validation[0][0] < validation[-1][0] < test[0][0]):
        raise ValueError("Splits must be chronological and nonoverlapping")
    # Visit features look only at dates before the one being predicted and term
    # features come from the calendar, so the combined series supports
    # one-day-ahead forecasts across split boundaries.
    features = history(train + validation + test, load_terms())
    print("Split                Days  Weekday MAE  Weekday RMSE  Feature MAE  Feature RMSE  Constant MAE")
    fitted = []
    for label, training, target in (
        ("Validation", train, validation),
        ("Exploratory test", train + validation, test),
    ):
        scores, model = evaluate(training, target, features)
        fitted.append((label, training, target, model, scores[2]))
        print(f"{label:<20} {len(target):>4}" + "".join(
            f"  {score:>{width}.2f}" for score, width in zip(scores, (11, 12, 11, 12, 12))
        ))
    for label, _, _, model, _ in fitted:
        print(f"\nFeature regression coefficients ({label.lower()} fit)")
        print(f"  {'intercept (Monday, no break)':<34} {model.intercept:>8.2f}")
        for name, coefficient in zip(model.names, model.coefficients):
            print(f"  {name:<34} {coefficient:>8.2f}")
    results, explanations = [], []
    for label, training, target, model, feature_mae in fitted:
        explanation = shap_explanation(model, target)
        rows = explanation_rows(training, target, features, model, explanation, feature_mae)
        print_tables(label, target, feature_mae, rows)
        results.append((label, len(target), feature_mae, model, rows))
        explanations.append(explanation)
    write_report(REPORT, results)
    print(f"\nSaved coefficients and explainability tables to {REPORT}")
    for (label, _, target, model, _), explanation in zip(fitted, explanations):
        show_plots(label, target, model, explanation)


if __name__ == "__main__":
    main()