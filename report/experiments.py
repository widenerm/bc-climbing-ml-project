#!/usr/bin/env python3
"""Extra experiments and figures for the final report (report/main.tex).

Run from the repo root after installing requirements.txt:

    python3 report/experiments.py

It reuses model.py and arima.py unchanged and writes report/experiment_results.md
and the figures in report/figures/. Model choices are made on validation only;
test numbers are printed once, for the models already chosen on validation.
"""

import itertools
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import arima as A  # noqa: E402
import model as M  # noqa: E402

OUT = ROOT / "report"
FIGURES = OUT / "figures"
BOOTSTRAP = 5000
SEED = 0
INNER_CUT = date(2024, 8, 1)  # tree tuning: fit on 2023-24, score on 2024-25 (both inside training)

# Colours: the first three slots of a colour-blind-checked categorical palette, plus ink greys.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

LABELS = {  # short feature names for figures
    "weekday: Tuesday": "Tuesday", "weekday: Wednesday": "Wednesday", "weekday: Thursday": "Thursday",
    "weekday: Friday": "Friday", "weekday: Saturday": "Saturday", "weekday: Sunday": "Sunday",
    "academic break": "Academic break", "spring term": "Spring term", "weeks into term": "Weeks into term",
    "last 7 days of term": "Last week of term", "first 7 days of term": "First week of term",
    "competition day": "Competition day", "visits 364 days earlier": "Visits 364 days earlier",
    "no record 364 days earlier": "No record 364 days earlier", "visits 7 days earlier": "Visits 7 days earlier",
    "no record 7 days earlier": "No record 7 days earlier", "previous 5-date average": "Previous 5-day average",
}
GROUPS = {
    "Break features": ["academic break", "break type:"],
    "Term features (all four)": ["spring term", "weeks into term", "last 7 days of term", "first 7 days of term"],
    "First week of term only": ["first 7 days of term"],
    "Last week of term only": ["last 7 days of term"],
    "Competition day": ["competition day"],
    "7-day lag (value and flag)": ["visits 7 days earlier", "no record 7 days earlier"],
    "364-day lag (value and flag)": ["visits 364 days earlier", "no record 364 days earlier"],
    "5-day average": ["previous 5-date average"],
}

lines = []


def emit(text=""):
    print(text)
    lines.append(text)


def mae(pred, y):
    return float(np.mean(np.abs(pred - y)))


def rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def paired_ci(pred_a, pred_b, y, seed=SEED):
    """95% paired-bootstrap interval for MAE(a) - MAE(b) over the target days."""
    diff = np.abs(pred_a - y) - np.abs(pred_b - y)
    idx = np.random.default_rng(seed).integers(0, len(y), size=(BOOTSTRAP, len(y)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def table(header, rows):
    emit("| " + " | ".join(header) + " |")
    emit("|---|" + "---:|" * (len(header) - 1))
    for row in rows:
        emit("| " + " | ".join(row) + " |")
    emit()


# ---------------------------------------------------------------- predictions
(train, validation, test), features = M.load_dataset()
runs = {"Validation": (train, validation), "Test": (train + validation, test)}
preds, truth, models = {}, {}, {}
for label, (training, target) in runs.items():
    weekday_means, overall_mean = M.fit(training)
    _, _, ols_predict, _ = M.fit_regression(training, features)
    orders, _, arima = A.arima_forecast([(r[0], r[1]) for r in training], [(r[0], r[1]) for r in target])
    truth[label] = np.array([r[1] for r in target], dtype=float)
    preds[label] = {
        "Constant (training mean)": np.full(len(target), overall_mean),
        "Day of week": np.array([weekday_means[r[0].weekday()] for r in target]),
        "Seasonal ARIMA": np.array([arima[r[0]] for r in target]),
        "Feature regression": np.array([ols_predict(r) for r in target]),
    }
    models[label] = orders

emit("# Report experiments")
emit()
emit("Written by `python3 report/experiments.py`. Errors are in visits per open day. "
     f"Intervals are 95% paired-bootstrap intervals ({BOOTSTRAP} resamples of the target days, seed {SEED}).")
emit()
emit("## Main comparison")
emit()
rows = []
for label in runs:
    y, p = truth[label], preds[label]
    for name, pred in p.items():
        d, lo, hi = paired_ci(pred, p["Day of week"], y)
        f, flo, fhi = paired_ci(pred, p["Feature regression"], y)
        rows.append((label, name, f"{mae(pred, y):.2f}", f"{rmse(pred, y):.2f}", f"{np.mean(pred - y):+.2f}",
                     "" if name == "Day of week" else f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                     "" if name == "Feature regression" else f"{f:+.2f} [{flo:+.2f}, {fhi:+.2f}]"))
table(["Split", "Model", "MAE", "RMSE", "Mean error", "MAE minus day of week", "MAE minus feature regression"], rows)
emit(f"ARIMA orders: validation {models['Validation']}, test {models['Test']}.")
emit()
keep = np.array([not features[r[0]]["competition"] for r in validation])
yk, pk = truth["Validation"][keep], {k: v[keep] for k, v in preds["Validation"].items()}
d, lo, hi = paired_ci(pk["Seasonal ARIMA"], pk["Feature regression"], yk)
emit(f"Validation without its {int((~keep).sum())} competition days ({int(keep.sum())} days): " + ", ".join(
    f"{k} MAE {mae(v, yk):.2f}" for k, v in pk.items()) + f"; ARIMA minus regression {d:+.2f} [{lo:+.2f}, {hi:+.2f}].")
emit()
emit("Visits on open days: " + ", ".join(f"{n} {sum(r[1] for r in rows_)}" for n, rows_ in
                                       (("train", train), ("validation", validation), ("test", test))) + ".")
emit()

# ---------------------------------------------------------------- ablation
emit("## Feature-group ablation (refit without the group)")
emit()
original_design = M.design


def without(prefixes):
    def design(row, feats, break_types):
        return {k: v for k, v in original_design(row, feats, break_types).items()
                if not any(k.startswith(p) for p in prefixes)}
    return design


rows = []
for name, prefixes in GROUPS.items():
    M.design = without(prefixes)
    out = []
    for label, (training, target) in runs.items():
        _, _, predict, _ = M.fit_regression(training, features)
        out.append(np.array([predict(r) for r in target]))
    M.design = original_design
    d, lo, hi = paired_ci(out[0], preds["Validation"]["Feature regression"], truth["Validation"])
    rows.append((name, f"{mae(out[0], truth['Validation']):.2f}", f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                 f"{mae(out[1], truth['Test']):.2f}"))
rows.insert(0, ("Nothing (full model)", f"{mae(preds['Validation']['Feature regression'], truth['Validation']):.2f}",
                "", f"{mae(preds['Test']['Feature regression'], truth['Test']):.2f}"))
table(["Dropped group", "Validation MAE", "Change [95% CI]", "Test MAE (descriptive)"], rows)

# ---------------------------------------------------------------- flexible models (validation only)
emit("## More flexible models on the same features (validation only)")
emit()
breaks = sorted(k for k, c in __import__("collections").Counter(
    k for _, _, b, k in train if b).items() if c >= M.MIN_BREAK_DAYS)
usable = lambda rows_: [r for r in rows_ if features[r[0]]["rolling"] is not None]  # noqa: E731
names = [n for n in M.design(usable(train)[0], features, breaks) if not n.startswith("intercept")]


def X(rows_):
    return np.array([[M.design(r, features, breaks)[n] for n in names] for r in rows_], dtype=float)


def y_of(rows_):
    return np.array([r[1] for r in rows_], dtype=float)


def interactions(a):
    """Add weekday x (spring term, weeks into term, academic break) products."""
    idx = {n: i for i, n in enumerate(names)}
    days = [i for n, i in idx.items() if n.startswith("weekday:")]
    extra = [a[:, d] * a[:, idx[k]] for d in days for k in ("spring term", "weeks into term", "academic break")]
    return np.column_stack([a, *extra])


Xtr, ytr, Xva, yva = X(usable(train)), y_of(usable(train)), X(validation), y_of(validation)
base = preds["Validation"]["Feature regression"]
flexible = {
    "OLS + weekday interactions": (make_pipeline(StandardScaler(), LinearRegression()), interactions),
    "Poisson regression (log link)": (make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=2000)), None),
    "Random forest (default settings)": (RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                                                               random_state=SEED, n_jobs=-1), None),
    "Gradient boosting (default settings)": (HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20, random_state=SEED), None),
}
flex_rows = [("Feature regression (OLS)", f"{mae(base, yva):.2f}", f"{rmse(base, yva):.2f}", "", "")]
for name, (est, transform) in flexible.items():
    t = transform or (lambda a: a)
    est.fit(t(Xtr), ytr)
    p = est.predict(t(Xva))
    d, lo, hi = paired_ci(p, base, yva)
    flex_rows.append((name, f"{mae(p, yva):.2f}", f"{rmse(p, yva):.2f}", f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", ""))

inner_fit = usable([r for r in train if r[0] < INNER_CUT])
inner_val = [r for r in train if r[0] >= INNER_CUT]
grids = {
    "Gradient boosting (tuned)": (lambda **k: HistGradientBoostingRegressor(random_state=SEED, **k), [
        dict(max_depth=d, learning_rate=lr, max_iter=it, min_samples_leaf=leaf, l2_regularization=l2)
        for d, lr, it, leaf, l2 in itertools.product([2, 3, 4], [0.03, 0.1], [100, 300], [10, 30], [0.0, 1.0])]),
    "Random forest (tuned)": (lambda **k: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **k), [
        dict(min_samples_leaf=leaf, max_features=mf, max_depth=md)
        for leaf, mf, md in itertools.product([2, 5, 10, 20], [0.33, 0.6, 1.0], [None, 6])]),
}
ols_inner = M.fit_regression([r for r in train if r[0] < INNER_CUT], features)[2]
ols_inner_mae = mae(np.array([ols_inner(r) for r in inner_val]), y_of(inner_val))
for name, (make, grid) in grids.items():
    scored = []
    for params in grid:
        est = make(**params).fit(X(inner_fit), y_of(inner_fit))
        scored.append((mae(est.predict(X(inner_val)), y_of(inner_val)), params))
    best_inner, best = min(scored, key=lambda s: s[0])
    p = make(**best).fit(Xtr, ytr).predict(Xva)
    d, lo, hi = paired_ci(p, base, yva)
    flex_rows.append((name, f"{mae(p, yva):.2f}", f"{rmse(p, yva):.2f}", f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                      f"{best_inner:.2f} ({len(grid)} settings; best {best})"))
table(["Model", "Validation MAE", "Validation RMSE", "Minus OLS [95% CI]", "Inner MAE (2023-24 to 2024-25)"],
      flex_rows)
emit(f"OLS inner MAE (fit 2023-24, score 2024-25): {ols_inner_mae:.2f}. Training rows: {len(ytr)}; "
     f"features: {len(names)}.")
emit()

# ---------------------------------------------------------------- error analysis
emit("## Where the models fail")
emit()
terms = M.load_terms()


def phase(day):
    f = features[day]
    if f["term_start"]:
        return "First week of term"
    if f["finals"]:
        return "Last week of term"
    if not any(s <= day <= e for s, e in terms):
        return "Between terms"
    return "Rest of term"


for label, (_, target) in runs.items():
    y = truth[label]
    groups = defaultdict(list)
    for i, r in enumerate(target):
        groups[M.DAY_NAMES[r[0].weekday()]].append(i)
        groups["Weekdays (Mon-Fri)" if r[0].weekday() < 5 else "Weekends"].append(i)
        groups[phase(r[0])].append(i)
        if r[1] <= 1:
            groups["Open days with 0-1 visits"].append(i)
        if features[r[0]]["competition"]:
            groups["Competition days"].append(i)
    order = M.DAY_NAMES + ["Weekdays (Mon-Fri)", "Weekends", "First week of term", "Rest of term",
                           "Last week of term", "Between terms", "Open days with 0-1 visits", "Competition days"]
    rows = []
    for g in order:
        if g not in groups:
            continue
        ix = np.array(groups[g])
        rows.append((g, str(len(ix)), f"{y[ix].mean():.1f}") + tuple(
            f"{mae(preds[label][m][ix], y[ix]):.2f} ({np.mean(preds[label][m][ix] - y[ix]):+.1f})"
            for m in ("Day of week", "Seasonal ARIMA", "Feature regression")))
    emit(f"### {label}: MAE (mean signed error) by group")
    emit()
    table(["Group", "Days", "Mean visits", "Day of week", "Seasonal ARIMA", "Feature regression"], rows)

    err = preds[label]["Feature regression"] - y
    worst = np.argsort(-np.abs(err))[:10]
    emit(f"### {label}: largest feature-regression errors (predicted minus actual)")
    emit()
    table(["Date", "Weekday", "Actual", "Regression", "Error", "ARIMA", "Day of week"], [
        (str(target[i][0]), M.DAY_NAMES[target[i][0].weekday()], str(target[i][1]),
         f"{preds[label]['Feature regression'][i]:.1f}", f"{err[i]:+.1f}", f"{preds[label]['Seasonal ARIMA'][i]:.1f}",
         f"{preds[label]['Day of week'][i]:.1f}") for i in worst])
    share = np.sort(np.abs(err))[::-1]
    emit(f"Top 10 days carry {share[:10].sum() / share.sum():.0%} of total absolute error; "
         f"median absolute error {np.median(np.abs(err)):.2f}.")
    emit()

# Level shift: mean visits on open weekdays per split, and in each term.
emit("### Level shift across splits (open Mon-Fri days)")
emit()
rows = []
for name, rows_ in (("Train", train), ("Validation", validation), ("Test", test)):
    wk = [r[1] for r in rows_ if r[0].weekday() < 5]
    rows.append((name, str(len(wk)), f"{np.mean(wk):.1f}", str(sum(r[0].weekday() >= 5 for r in rows_))))
table(["Split", "Open weekdays", "Mean visits", "Open weekend days"], rows)
term_rows = []
for start, end in terms:
    wk = [r[1] for r in train + validation + test if start <= r[0] <= end and r[0].weekday() < 5]
    wed = [r[1] for r in train + validation + test if start <= r[0] <= end and r[0].weekday() == 2]
    other = [r[1] for r in train + validation + test if start <= r[0] <= end and r[0].weekday() in (0, 1, 3, 4)]
    if wk:
        term_rows.append((f"{start} to {end}", str(len(wk)), f"{np.mean(wk):.1f}",
                          f"{np.mean(wed) - np.mean(other):+.1f}"))
table(["Term", "Open weekdays", "Mean weekday visits", "Wednesday minus other weekdays"], term_rows)

# Where the regression's test bias comes from: the mean SHAP value of each feature over test days
# (coefficient times the change in the feature's mean from training to test).
emit("### Test bias of the feature regression, by feature (mean SHAP value over test days)")
emit()
fitted = M.ExplainableModel(train + validation, features)
background, target_matrix = fitted.background, fitted.build(test)
shift = fitted.coefficients * (target_matrix.mean(axis=0) - background.mean(axis=0))
level = fitted.predict_matrix(background).mean() - truth["Test"].mean()
table(["Part", "Visits"], [("Mean training prediction minus mean test count", f"{level:+.2f}")] + [
    (n, f"{c:+.2f}") for n, c in sorted(zip(fitted.names, shift), key=lambda z: -abs(z[1]))] + [
    ("Total (mean forecast minus mean actual)", f"{level + shift.sum():+.2f}")])

(OUT / "experiment_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- figures
FIGURES.mkdir(parents=True, exist_ok=True)

# Figure: the series and the split.
fig, ax = plt.subplots(figsize=(6.9, 1.75))
colors = {"Train": BLUE, "Validation": ORANGE, "Test": AQUA}
for name, rows_ in (("Train", train), ("Validation", validation), ("Test", test)):
    d = [r[0] for r in rows_]
    v = [r[1] for r in rows_]
    ax.scatter(d, v, s=3, color=colors[name], linewidths=0, label=f"{name} ({len(rows_)} open days)")
ax.set_ylabel("Visits per open day")
ax.set_ylim(0, None)
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, markerscale=3, ncol=3, handletextpad=0.2)
fig.savefig(FIGURES / "series.pdf")
plt.close(fig)

# Figure: validation forecasts against actual visits, weekly means so the lines are readable.
fig, ax = plt.subplots(figsize=(6.9, 1.75))
days = [r[0] for r in validation]
y = truth["Validation"]
ax.scatter(days, y, s=3, color=MUTED, linewidths=0, label="Actual", zorder=1)
# Break the lines at closures longer than a week (winter and spring breaks) instead of bridging them.
gap = [i for i in range(1, len(days)) if (days[i] - days[i - 1]).days > 7]
for name, color in (("Seasonal ARIMA", ORANGE), ("Feature regression", BLUE)):
    xs, ys = list(days), list(preds["Validation"][name])
    for i in reversed(gap):
        xs.insert(i, days[i - 1]); ys.insert(i, np.nan)
    ax.plot(xs, ys, color=color, linewidth=0.7, label=name, zorder=2)
ax.set_ylabel("Visits per open day")
ax.set_ylim(0, None)
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3, markerscale=3, handlelength=1.5)
fig.savefig(FIGURES / "validation_forecasts.pdf")
plt.close(fig)

# Figure: MAE by weekday (validation) for three models.
fig, ax = plt.subplots(figsize=(3.3, 1.6))
models_ = (("Day of week", AQUA), ("Seasonal ARIMA", ORANGE), ("Feature regression", BLUE))
x = np.arange(7)
width = 0.26
for k, (name, color) in enumerate(models_):
    vals = []
    for wd in range(7):
        ix = np.array([i for i, r in enumerate(validation) if r[0].weekday() == wd])
        vals.append(mae(preds["Validation"][name][ix], truth["Validation"][ix]))
    ax.bar(x + (k - 1) * width, vals, width - 0.03, color=color, label=name)
ax.set_xticks(x, [d[:3] for d in M.DAY_NAMES])
ax.set_ylabel("Validation MAE")
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1)
fig.savefig(FIGURES / "mae_by_weekday.pdf")
plt.close(fig)

# Figure: SHAP beeswarm for the validation fit.
explainer_model = M.ExplainableModel(train, features)
explanation = M.shap_explanation(explainer_model, validation)
explanation.feature_names = [LABELS.get(n, n) for n in explainer_model.names]
np.random.seed(SEED)
shap.plots.beeswarm(explanation, max_display=10, show=False, plot_size=(3.3, 2.5), color_bar=True, s=7)
fig = plt.gcf()
main_ax, bar_ax = fig.axes[0], fig.axes[-1]
main_ax.set_xlabel("SHAP value (visits)", fontsize=8)
main_ax.tick_params(labelsize=7)
bar_ax.tick_params(labelsize=7)
bar_ax.set_ylabel("Feature value", fontsize=7)
plt.savefig(FIGURES / "shap_beeswarm_val.pdf")
plt.close("all")
print(f"Wrote {OUT / 'experiment_results.md'} and figures in {FIGURES}")
