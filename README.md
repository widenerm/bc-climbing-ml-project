# BC climbing wall daily arrivals

An anonymized daily dataset, a weekday-only regression baseline, a feature regression with explanations, and an ARIMA model for forecasting recorded wall visits. From the repo root:

```bash
python3 -m pip install -r requirements.txt
python3 model.py   # baselines, feature regression, explainability tables and SHAP plots
python3 arima.py   # seasonal ARIMA on the visit series alone
```

`model.py` writes [explainability_results.md](explainability_results.md) and the plots in `shap-plots/`; see [results.md](results.md) for all scores.

`data/train.csv` contains 2022–23 and 2023–24 (467 dates), `data/validation.csv` contains 2024–25 (229 dates), and `data/test.csv` contains 2025–26 (228 dates). Each row has a date, academic year, recorded visit count, BC academic-break flag, and break type. The baseline uses **only the date's weekday**. The feature regression adds the break flag, an indicator for each break type with at least 5 training dates, term features (a spring-term flag, weeks since the term started, a flag for the first 7 days of the term, and a flag for the last 7 days of the term as an approximate finals period), a competition-day flag from `data/competitions.csv`, visits 7 and 364 days earlier (the same weekday a week and about a year back, each with an indicator when that date has no record), and the average of the previous 5 recorded dates. Neither model uses hours or closures. Features are computed in `model.py` from the existing columns, `data/terms.csv` and `data/competitions.csv`; the visit CSV files are unchanged. See [results.md](results.md) for the scores.

`data/terms.csv` gives each term's start and end. These dates were **derived from this dataset**, not copied from a registrar calendar: a term starts at the first non-break date after summer break or a gap of more than 14 days, and ends at the last non-break date before the next such boundary. They match the usual BC pattern (fall from late August to about December 20, spring from mid-January to about May 14), but the end dates depend on which dates were retained. The "last 7 days of term" flag is therefore an approximation of finals. For a future model revision, replace the inferred dates with the official academic-calendar dates linked below.

The lag and rolling-average features use observed visits from earlier dates, so the feature regression is a **one-day-ahead** forecast: it assumes counts through the previous recorded date are known. Removed dates are skipped, so "previous 5" means the previous 5 retained dates, which can span a closure or the gap between academic years.

Cleaning: A dated log entry counts once if it has a check-in or check-out time; entries with neither time were excluded. Official BC academic calendars identified breaks. Zero-visit break dates and documented scheduled wall closures were removed; dates with recorded visits were retained even during breaks. Names and individual visit times are absent from the shared data.

**Limit:** Keeping a break date when visits were recorded uses the outcome to select dates. These scores describe the filtered sample and are not an unbiased estimate for forecasting every future calendar date. The test year was inspected during development, so its score is exploratory. A future evaluation needs a calendar of opening dates known in advance and a fresh held-out period.

## Cleaned data

`data/cleaned-22-23-kept/` and `data/cleaned-22-23-removed/` use the same splits as `data/`, cover the academic year (first day of classes to the last exam, no summer), and decide which dates count from published schedules instead of visit counts. The `-removed` version drops 2022–23 from training.

- `open`: `no` marks a removed date. Status comes from the wall and recreation center calendars (2023-08-24 onward), elsewhere from rules matching the 2023–24 closures: breaks, holidays, the last exam day and home football before 16:00. On 2024–26 the rules catch 70–80% of closures.
- `closure_reason`: `calendar` for calendar closures, otherwise the rule that closed the date.
- `certain`: `yes` if from a calendar, `no` if from the rules (all of 2022–23, plus calendar gaps 2024-01-04 to 2024-01-15 and 2025-12-07).
- `academic_break` and `break_types`: the same catalog break periods as `data/*.csv`, given for every date.
- Zero-visit open dates are kept. 2022-10-10 was missing from the original data and is added with 0 visits.

`model.py` scores both models on the open dates, with features built from each variant's own open dates. Validation MAE falls from 9.92 to 9.00 (`-kept`) and 8.36 (`-removed`) for the weekday model, and moves from 7.97 to 7.53 (`-kept`) and 7.93 (`-removed`) for the feature regression. See [results.md](results.md).

**Scripts** (`data/cleaning-scripts/`, in order): `combine_wall_use_logs.py` combines the wall-use workbooks into a private sessions CSV, `build_data.py` writes daily counts to `data/*.csv`, `build_break_filtered.py` filters them in place, and `build_calendar_cleaned.py` produces `data/cleaned-22-23-*/`. From the repo root:

```bash
python3 -m pip install openpyxl  # first script only
python3 data/cleaning-scripts/combine_wall_use_logs.py --input-dir path/to/workbooks
python3 data/cleaning-scripts/build_data.py --source path/to/workbooks/combined_wall_use_sessions.csv
python3 data/cleaning-scripts/build_break_filtered.py
python3 data/cleaning-scripts/build_calendar_cleaned.py
```

Alternatively, `clean_data.py` runs every step in order, from the workbooks or from an existing sessions CSV:

```bash
python3 data/cleaning-scripts/clean_data.py --input-dir path/to/workbooks
python3 data/cleaning-scripts/clean_data.py --sessions path/to/combined_wall_use_sessions.csv
```

The workbooks and the sessions CSV contain names, so they are not in the repo; ask the team for them and keep them outside the repo (any folder, passed by path). The first three steps need them. `build_calendar_cleaned.py` needs only the committed `data/*.csv`, so anyone can rerun it. Each step prints its audit summary when run on its own.

**Sources**
- [Climbing wall calendar](https://calendar.google.com/calendar/ical/c_1e111c7c4da9d62ae02ce91e4849e9d27c60ea7f49314d269efeb893045586d1%40group.calendar.google.com/public/basic.ics) and [recreation center hours calendar](https://calendar.google.com/calendar/ical/c_66067820d8c4a84134a07dfe68dac2880eb09e9c456d40cd2bfe8425daa37c7f%40group.calendar.google.com/public/basic.ics), both embedded on [BC Campus Recreation – Hours](https://www.bc.edu/bc-web/offices/rec/about/hours.html)
- [BC academic calendar](https://calendar.google.com/calendar/ical/bc.edu_s713lgtah4c7vkh0rgmct642gg%40group.calendar.google.com/public/basic.ics), linked from the [Registrar](https://www.bc.edu/bc-web/offices/student-services/registrar/academic-calendar.html)
- Home football schedules: [2022](https://en.wikipedia.org/wiki/2022_Boston_College_Eagles_football_team), [2023](https://en.wikipedia.org/wiki/2023_Boston_College_Eagles_football_team), [2024](https://en.wikipedia.org/wiki/2024_Boston_College_Eagles_football_team), [2025](https://en.wikipedia.org/wiki/2025_Boston_College_Eagles_football_team)
