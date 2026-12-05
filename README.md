# BC climbing wall daily arrivals

An anonymized daily dataset and a weekday-only regression baseline for forecasting recorded wall visits. Run `python3 model.py`; it needs only the Python standard library.

`data/train.csv` contains 2022–23 and 2023–24 (467 dates), `data/validation.csv` contains 2024–25 (229 dates), and `data/test.csv` contains 2025–26 (228 dates). Each row has a date, academic year, recorded visit count, BC academic-break flag, and break type. The model uses **only the date's weekday**; it does not use hours, closures, or the break fields. See [results.md](results.md) for the initial scores.

Cleaning: A dated log entry counts once if it has a check-in or check-out time; entries with neither time were excluded. Official BC academic calendars identified breaks. Zero-visit break dates and documented scheduled wall closures were removed; dates with recorded visits were retained even during breaks. Names and individual visit times are absent from the shared data.

**Limit:** Keeping a break date when visits were recorded uses the outcome to select dates. These scores describe the filtered sample and are not an unbiased estimate for forecasting every future calendar date. The test year was inspected during development, so its score is exploratory. A future evaluation needs a calendar of opening dates known in advance and a fresh held-out period.

## Cleaned data

`data/cleaned-22-23-kept/` and `data/cleaned-22-23-removed/` use the same splits as `data/`, cover the academic year (first day of classes to the last exam, no summer), and decide which dates count from published schedules instead of visit counts. The `-removed` version drops 2022–23 from training.

- `open`: `no` marks a removed date. Status comes from the wall and recreation center calendars (2023-08-24 onward), elsewhere from rules matching the 2023–24 closures: breaks, holidays, the last exam day and home football before 16:00. On 2024–26 the rules catch 70–80% of closures.
- `closure_reason`: `calendar` for calendar closures, otherwise the rule that closed the date.
- `certain`: `yes` if from a calendar, `no` if from the rules (all of 2022–23, plus calendar gaps 2024-01-04 to 2024-01-15 and 2025-12-07).
- Zero-visit open dates are kept. 2022-10-10 was missing from the original data and is added with 0 visits.

Weekday-model validation MAE falls from 9.92 to 9.00 (`-kept`) and 8.36 (`-removed`). See [results.md](results.md).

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
