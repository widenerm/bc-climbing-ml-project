# BC climbing wall daily arrivals

An anonymized daily dataset, a weekday-only regression baseline, a feature regression with explanations, and an ARIMA model for forecasting recorded wall visits. From the repo root:

```bash
python3 -m pip install -r requirements.txt
python3 model.py   # baselines, feature regression, explainability tables and SHAP plots
python3 arima.py   # seasonal ARIMA on the visit series alone
```

`model.py` writes [explainability_results.md](explainability_results.md) and the plots in `shap-plots/`; see [results.md](results.md) for all scores.

The final report is in `report/` (CVPR 2026 LaTeX template; `main.tex`, or upload the folder to Overleaf). `python3 report/experiments.py` reproduces its extra numbers and figures (bootstrap intervals, feature ablation, flexible models, error analysis) in `report/experiment_results.md` and `report/figures/`.

`data/train.csv` contains 2023–24 and 2024–25, `data/validation.csv` contains 2025–26, and `data/test.csv` contains fall 2026 (2026-08-31 to 2026-12-06, the last fully logged day). Each split covers the academic year, from the first day of fall classes to the last spring exam (no summer). 2022–23 is left out because no wall calendar covers it, so its open days could only be guessed, and training without it scored better on validation (see [results.md](results.md)). Each row has:

- `date`, `academic_year` and `recorded_checkins`: dated log entries with a check-in or check-out time. Zero-visit dates are kept.
- `open`: `no` marks a date the wall was closed. Both models train and score on `open = yes` only. Status comes from published schedules, never from visit counts.
- `certain` and `closure_reason`: `certain = yes` and reason `calendar` come from the wall and recreation center calendars. Where the calendars are silent (2024-01-04 to 2024-01-15, 2025-12-07 and 2026-09-08 to 2026-09-11), rules matching the 2023–24 closures decide and `certain = no`.
- `academic_break` and `break_types`: BC catalog break periods, given for every date.

In fall 2026 the wall is closed on weekends, except for the 2026-11-14 competition, so the test set is almost all weekdays.

The baseline uses **only the date's weekday**. The feature regression adds the break flag, an indicator for each break type with at least 5 training dates, term features (a spring-term flag, weeks since the term started, a flag for the first 7 days of the term, and a flag for the last 7 days of the term as an approximate finals period), a competition-day flag from `data/competitions.csv` (dates from the climbing wall calendar), visits 7 and 364 days earlier (the same weekday a week and about a year back, each with an indicator when that date has no record), and the average of the previous 5 open dates. `data/terms.csv` gives each term's first class day and last exam day from the BC academic calendar.

The lag and rolling-average features use observed visits from earlier dates, so the feature regression is a **one-day-ahead** forecast: it assumes counts through the previous open date are known. Closed dates are skipped, so "previous 5" means the previous 5 open dates, which can span a closure or the gap between academic years.

**Scripts** (`data/cleaning-scripts/`, in order):

1. `combine_wall_use_logs.py` reads the wall-use logs (Excel workbooks and the 2026–27 Google Sheets CSV export) into a private sessions CSV. Use `--only` to read some of the logs.
2. `build_data.py` counts timed, in-period entries per day into `data/daily_counts.csv`.
3. `build_calendar_cleaned.py` marks each academic-year date open or closed and writes `data/{train,validation,test}.csv`.

From the repo root:

```bash
python3 -m pip install openpyxl  # workbooks only
python3 data/cleaning-scripts/combine_wall_use_logs.py --input-dir path/to/logs
python3 data/cleaning-scripts/build_data.py --source path/to/logs/combined_wall_use_sessions.csv
python3 data/cleaning-scripts/build_calendar_cleaned.py
```

`build_data.py` and `clean_data.py --sessions` accept several sessions CSVs, for example an older combined CSV plus one made with `--only` for a new log. `clean_data.py` runs every step in order:

```bash
python3 data/cleaning-scripts/clean_data.py --input-dir path/to/logs
python3 data/cleaning-scripts/clean_data.py --sessions path/to/combined_wall_use_sessions.csv path/to/sessions_2026_27.csv
```

The logs and sessions CSVs contain names, so they are not in the repo; ask the team for them and keep them outside the repo (any folder, passed by path). The first two steps need them. `build_calendar_cleaned.py` needs only the committed `data/daily_counts.csv`, so anyone can rerun it. Each step prints its audit summary when run on its own.

**Sources**
- [Climbing wall calendar](https://calendar.google.com/calendar/ical/c_1e111c7c4da9d62ae02ce91e4849e9d27c60ea7f49314d269efeb893045586d1%40group.calendar.google.com/public/basic.ics) and [recreation center hours calendar](https://calendar.google.com/calendar/ical/c_66067820d8c4a84134a07dfe68dac2880eb09e9c456d40cd2bfe8425daa37c7f%40group.calendar.google.com/public/basic.ics), both embedded on [BC Campus Recreation – Hours](https://www.bc.edu/bc-web/offices/rec/about/hours.html)
- [BC academic calendar](https://calendar.google.com/calendar/ical/bc.edu_s713lgtah4c7vkh0rgmct642gg%40group.calendar.google.com/public/basic.ics), linked from the [Registrar](https://www.bc.edu/bc-web/offices/student-services/registrar/academic-calendar.html)

**Who is responsible for which files**

| Files | Responsible |
|---|---|
| `data/cleaning-scripts/`, `data/daily_counts.csv`, `data/competitions.csv`, `data/{train,validation,test}.csv` | Halit Ozgur |
| `data/terms.csv` | Michael Tran |
| `model.py` | Michael Tran (feature regression), Michael Widener (constant and day-of-week baselines), Julie Compston (SHAP, permutation and drop-column importance), Halit Ozgur (competition-day and first-week features, dropping features constant in training) |
| `arima.py` | Julie Compston |
| `explainability_results.md`, `shap-plots/` | Julie Compston |
| `results.md` | Whole team |
| `requirements.txt`, `report/experiments.py`, `report/experiment_results.md`, `report/figures/` | Michael Widener |
| `report/` (LaTeX sources) | Whole team; the report's Contributions section says who wrote each section |

**AI Disclosure**

Claude (Anthropic) was used for testing, debugging, version control, and suggesting prose in the report; team members verified all AI-assisted code, results and text.
