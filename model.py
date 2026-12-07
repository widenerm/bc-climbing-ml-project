#!/usr/bin/env python3
"""Weekday baseline and a feature regression for daily recorded wall visits."""

import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # plots are saved to files, so no windows open
import matplotlib.pyplot as plt
import numpy as np
import shap


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PLOTS = ROOT / "shap-plots"
EXPLANATIONS = ROOT / "explainability_results.md"
PLOT_PREFIXES = {"Validation": "val", "Exploratory test": "exp-test"}
SPLITS = ("train", "validation", "test")
COLUMNS = ["date", "academic_year", "recorded_checkins", "academic_break", "break_types"]
CLEANED_COLUMNS = ["date", "academic_year", "open", "certain", "closure_reason", *COLUMNS[2:]]
CLEANED_VARIANTS = ("cleaned-22-23-kept", "cleaned-22-23-removed")
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LAG_DAYS = 364  # 52 weeks earlier: the same weekday at about the same point last year
WEEK_LAG_DAYS = 7  # the same weekday one week earlier
ROLLING_DAYS = 5  # previous recorded dates averaged; removed dates are skipped
MIN_BREAK_DAYS = 5  # a break type gets its own feature only with this many training dates
FINALS_DAYS = 7  # the last days of each term, approximating the exam period
TERM_START_DAYS = 7  # the first days of each term, when visits spike
LOCAL_EXAMPLES = 2  # number of worst-predicted dates explained one by one
PERMUTATION_REPEATS = 30  # shuffles per feature in permutation importance


def load(name):
    return read_rows(f"{name}.csv", COLUMNS)


def load_cleaned(variant, name):
    """Read the open dates of a schedule-cleaned split; closed dates are skipped."""
    return read_rows(f"{variant}/{name}.csv", CLEANED_COLUMNS, open_only=True)


def read_rows(name, columns, open_only=False):
    """Read (date, visits, on_break, break_type) rows from a CSV under data/."""
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"Unexpected columns in {name}")
        rows = []
        for row in reader:
            if open_only:
                if row["open"] not in ("yes", "no"):
                    raise ValueError(f"Open flag on {row['date']} must be yes or no")
                if row["open"] == "no":
                    continue
            day, visits = date.fromisoformat(row["date"]), int(row["recorded_checkins"])
            if visits < 0:
                raise ValueError(f"Negative count on {day}")
            if row["academic_break"] not in ("0", "1"):
                raise ValueError(f"Break flag on {day} must be 0 or 1")
            rows.append((day, visits, row["academic_break"] == "1", row["break_types"]))
    dates = [row[0] for row in rows]
    if not rows or dates != sorted(set(dates)):
        raise ValueError(f"Dates in {name} must be unique and ordered")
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


def load_competitions():
    """Read the dates of the wall's main climbing competitions."""
    with (DATA / "competitions.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["date", "event"]:
            raise ValueError("Unexpected columns in competitions.csv")
        return {date.fromisoformat(row["date"]) for row in reader}


def history(rows, terms, competitions):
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
            "term_start": term is not None and (day - term[0]).days < TERM_START_DAYS,
            "competition": day in competitions,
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
        f"first {TERM_START_DAYS} days of term": float(known["term_start"]),
        "competition day": float(known["competition"]),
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


def fit_regression(training, features):
    """OLS on the design features; returns names, coefficients, predictor and dropped names."""
    counts = Counter(break_type for _, _, on_break, break_type in training if on_break)
    break_types = sorted(kind for kind, count in counts.items() if count >= MIN_BREAK_DAYS)
    usable = [row for row in training if features[row[0]]["rolling"] is not None]
    all_names = list(design(usable[0], features, break_types))
    full = [list(design(row, features, break_types).values()) for row in usable]
    # A feature constant in training can't be separated from the intercept, so drop it.
    keep = [0] + [i for i in range(1, len(all_names)) if len({x[i] for x in full}) > 1]
    names = [all_names[i] for i in keep]
    dropped = [name for i, name in enumerate(all_names) if i not in keep]
    matrix = [[x[i] for i in keep] for x in full]
    targets = [row[1] for row in usable]
    gram = [[sum(x[i] * x[j] for x in matrix) for j in range(len(names))] for i in range(len(names))]
    moments = [sum(x[i] * y for x, y in zip(matrix, targets)) for i in range(len(names))]
    coefficients = solve(gram, moments)

    def predict(row):
        values = list(design(row, features, break_types).values())
        return sum(weight * values[i] for weight, i in zip(coefficients, keep))

    return names, coefficients, predict, dropped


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
    names, coefficients, predict, dropped = fit_regression(training, features)
    feature_mae, feature_rmse = metrics(target, predict)
    return (weekday_mae, weekday_rmse, feature_mae, feature_rmse, constant_mae), names, coefficients, dropped


def load_dataset(variant=None):
    """Load the original splits, or a cleaned variant's open dates, with features from that series."""
    splits = tuple(load(name) if variant is None else load_cleaned(variant, name) for name in SPLITS)
    train, validation, test = splits
    if not (train[-1][0] < validation[0][0] < validation[-1][0] < test[0][0]):
        raise ValueError("Splits must be chronological and nonoverlapping")
    return splits, history(train + validation + test, load_terms(), load_competitions())


def format_scores(scores):
    return "".join(f"  {score:>{width}.2f}" for score, width in zip(scores, (11, 12, 11, 12, 12)))


# Start Explainable AI

class ExplainableModel:
    """Adapter around the existing OLS regression for SHAP and importance tools."""

    def __init__(self, training, features):
        counts = Counter(kind for _, _, on_break, kind in training if on_break)
        self.break_types = sorted(kind for kind, count in counts.items() if count >= MIN_BREAK_DAYS)
        names, coefficients, _, _ = fit_regression(training, features)
        self.all_names = names
        self.training = [row for row in training if features[row[0]]["rolling"] is not None]
        self.feature_map = features
        self.intercept = float(coefficients[0])
        self.names = names[1:]
        self.coefficients = np.asarray(coefficients[1:], dtype=float)
        self.keep_names = names
        self.background = self.build(self.training)
        if self.background.ndim != 2 or len(self.background) == 0:
            raise ValueError("Explainability requires usable training rows")

    def build(self, rows):
        usable = [row for row in rows if self.feature_map[row[0]]["rolling"] is not None]
        matrix = []
        for row in usable:
            values = design(row, self.feature_map, self.break_types)
            matrix.append([values[name] for name in self.names])
        return np.asarray(matrix, dtype=float)

    def predict_matrix(self, matrix):
        return self.intercept + np.asarray(matrix) @ self.coefficients

    def predict(self, row):
        return float(self.predict_matrix(self.build([row])[0:1])[0])


def standardized_effects(model):
    """Coefficient times training standard deviation, in predicted visits."""
    return model.coefficients * model.background.std(axis=0)  
        
        
def shap_explanation(model, target):
    """Calculate exact linear SHAP values using all usable training rows as background."""
    data = model.build(target)
    masker = shap.maskers.Independent(model.background, max_samples=len(model.background))
    explainer = shap.LinearExplainer((model.coefficients, model.intercept), masker)
    baseline = float(np.ravel(explainer.expected_value)[0])
    full_baseline = float(model.predict_matrix(model.background).mean())
    if not np.isclose(baseline, full_baseline):
        raise ValueError("SHAP baseline does not match the mean training prediction")
    return shap.Explanation(
        values=explainer.shap_values(data),
        base_values=np.full(len(data), baseline),
        data=data,
        feature_names=model.names,
    )


def permutation_importance(model, target, repeats=PERMUTATION_REPEATS, seed=0):
    """Measure target-MAE increase after independently shuffling each feature."""
    rng = np.random.default_rng(seed)
    matrix = model.build(target)
    actual = np.asarray([row[1] for row in target], dtype=float)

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
        
def drop_feature_importance(model, target, full_mae):
    """Refit the linear model without each feature and measure target-MAE increase."""
    matrix = model.build(model.training)
    usable_target = [row for row in target if model.feature_map[row[0]]["rolling"] is not None]
    target_matrix = model.build(usable_target)
    y_train = np.asarray([row[1] for row in model.training])
    y_target = np.asarray([row[1] for row in usable_target])
    increases = []
    for column in range(len(model.names)):
        keep = [i for i in range(len(model.names)) if i != column]
        reduced = np.column_stack((np.ones(len(matrix)), matrix[:, keep]))
        coefficients = np.linalg.lstsq(reduced, y_train, rcond=None)[0]
        target_reduced = np.column_stack((np.ones(len(target_matrix)), target_matrix[:, keep]))
        prediction = target_reduced @ coefficients 
        increases.append(np.mean(np.abs(prediction - y_target)) - full_mae)
    return np.asarray(increases)


TABLE_HEADER = ["Feature", "Std. effect", "Mean abs SHAP", "Perm. +MAE", "Drop +MAE"]
TABLE_NOTES = [
    "**Std. effect:** change in predicted visits per +1 standard deviation of the feature.",
    "**Mean abs SHAP:** average size of the feature's push on a prediction, in visits.",
    "**Perm. +MAE:** how much the target MAE rises when the feature is shuffled across dates.",
    "**Drop +MAE:** how much the target MAE rises when the model is refit without the feature.",
]


def explanation_rows(training, target, model, explanation, full_mae):
    effects = standardized_effects(model)
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    permutation = permutation_importance(model, target)
    dropped = drop_feature_importance(model, target, full_mae)
    order = np.argsort(-mean_abs_shap)
    return [(model.names[i], effects[i], mean_abs_shap[i], permutation[i], dropped[i]) for i in order]


def print_tables(label, target, full_mae, rows):
    print(f"=== Explanations ({label.lower()} fit, {len(target)} target days, MAE {full_mae:.2f} visits) ===")
    print(f"  {'Feature':<34} {'Std. effect':>11} {'Mean |SHAP|':>11} {'Perm. +MAE':>10} {'Drop +MAE':>10}")
    for name, effect, shap_size, permuted, dropped in rows:
        print(f"  {name:<34} {effect:>+11.2f} {shap_size:>11.2f} {permuted:>10.2f} {dropped:>10.2f}")
    for note in TABLE_NOTES:
        print("  " + note.replace("**", ""))


def finish(title, filename, width=11, features=17):
    """Title, size and save the current figure under shap-plots/, then close it."""
    plt.gcf().set_size_inches(width, 0.4 * features + 2)
    plt.title(title)
    plt.tight_layout()
    PLOTS.mkdir(exist_ok=True)
    plt.savefig(PLOTS / filename, dpi=100)
    plt.close("all")
    return filename


def save_plots(label, target, model, explanation):
    """Save the beeswarm, bar and worst-day waterfall plots; return their file names."""
    prefix, count = PLOT_PREFIXES[label], len(model.names)
    np.random.seed(0)  # the beeswarm jitters points randomly; fixed so reruns give identical files
    shap.plots.beeswarm(explanation, max_display=count, show=False)
    saved = [finish(f"SHAP values by feature ({label.lower()} fit)", f"{prefix}-shap-beeswarm.png",
                    features=count)]
    shap.plots.bar(explanation, max_display=count, show=False)
    saved.append(finish(f"Mean |SHAP| by feature ({label.lower()} fit)", f"{prefix}-mean-abs-shap.png",
                        features=count))
    errors = [model.predict(row) - row[1] for row in target]
    worst = sorted(range(len(target)), key=lambda i: -abs(errors[i]))[:LOCAL_EXAMPLES]
    for rank, index in enumerate(worst, start=1):
        day, actual, *_ = target[index]
        shap.plots.waterfall(explanation[index], max_display=12, show=False)
        suffix = "" if rank == 1 else f"-{rank}"
        saved.append(finish(
            f"{day} ({DAY_NAMES[day.weekday()]}): actual {actual}, predicted {actual + errors[index]:.1f}",
            f"{prefix}-waterfall-example{suffix}.png", features=12))
    return saved


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def write_explanations(results):
    """Write explainability_results.md from the fits explained in main()."""
    lines = ["# Feature regression explainability", "",
             "Written by `python3 model.py`; rerun it instead of editing this file by hand."]
    for label, days, feature_mae, model, rows, plots in results:
        coefficients = [model.intercept, *model.coefficients]
        lines += ["", f"## {label}", "", f"Target days: {days}. Feature regression MAE: {feature_mae:.2f} visits.",
                  "", "### Coefficients", ""]
        lines += markdown_table(["Feature", "Coefficient"],
                                [(name, f"{value:.2f}") for name, value in zip(model.all_names, coefficients)])
        lines += ["", "### Explainability (sorted by mean absolute SHAP value)", ""]
        lines += markdown_table(TABLE_HEADER, [
            (name, f"{effect:+.2f}", f"{shap_size:.2f}", f"{permuted:.2f}", f"{dropped:.2f}")
            for name, effect, shap_size, permuted, dropped in rows])
        lines += [""] + [f"- {note}" for note in TABLE_NOTES]
        lines += ["", "### Plots", ""] + [f"![{plot}](shap-plots/{plot})" for plot in plots]
    EXPLANATIONS.write_text("\n".join(lines) + "\n", encoding="utf-8")

# End Explainable AI


def main():
    (train, validation, test), features = load_dataset()
    print("Split                Days  Weekday MAE  Weekday RMSE  Feature MAE  Feature RMSE  Constant MAE")
    fitted = []
    for label, training, target in (
        ("Validation", train, validation),
        ("Exploratory test", train + validation, test),
    ):
        scores, names, coefficients, _ = evaluate(training, target, features)
        fitted.append((label, names, coefficients))
        print(f"{label:<20} {len(target):>4}" + format_scores(scores))
    for label, names, coefficients in fitted:
        print(f"\nFeature regression coefficients ({label.lower()} fit)")
        for name, coefficient in zip(names, coefficients):
            print(f"  {name:<34} {coefficient:>8.2f}")

    # Every training dataset is scored on the same cleaned open dates.
    datasets = {"Original": ((train, validation, test), features)}
    datasets.update({variant: load_dataset(variant) for variant in CLEANED_VARIANTS})
    targets = datasets[CLEANED_VARIANTS[0]][0]
    if any(datasets[variant][0][1:] != targets[1:] for variant in CLEANED_VARIANTS):
        raise ValueError("Cleaned variants must share validation and test dates")
    print("\nSchedule-cleaned open dates")
    print("Split             Training data          Train  Days  Weekday MAE  Weekday RMSE"
          "  Feature MAE  Feature RMSE  Constant MAE")
    notes = []
    for label, index in (("Validation", 1), ("Exploratory test", 2)):
        target = targets[index]
        for name, (splits, series_features) in datasets.items():
            if any(row[0] not in series_features for row in target):
                raise ValueError(f"{name} has no features for some target dates")
            training = [row for split in splits[:index] for row in split]
            scores, _, _, dropped = evaluate(training, target, series_features)
            print(f"{label:<17} {name:<21} {len(training):>6} {len(target):>5}" + format_scores(scores))
            if dropped:
                notes.append(f"{label}, {name}: dropped {', '.join(dropped)} (constant in training)")
    print(*notes, sep="\n")


    # Start Explainable AI

    results = []
    explainability_fits = (
        ("Validation", train, validation),
        ("Exploratory test", train + validation, test),
    )
    for label, training, target in explainability_fits:
        model = ExplainableModel(training, features)
        feature_mae = metrics(target, model.predict)[0]
        explanation = shap_explanation(model, target)
        rows = explanation_rows(training, target, model, explanation, feature_mae)
        print_tables(label, target, feature_mae, rows)
        plots = save_plots(label, target, model, explanation)
        results.append((label, len(target), feature_mae, model, rows, plots))
    write_explanations(results)
    print(f"\nWrote {EXPLANATIONS.name} and {sum(len(r[-1]) for r in results)} plots in {PLOTS.name}/")

    # End Explainable AI

if __name__ == "__main__":
    main()