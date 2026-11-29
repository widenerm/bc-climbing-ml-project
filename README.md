# BC climbing wall daily arrivals

An anonymized daily dataset, a weekday-only regression baseline, and a feature regression for forecasting recorded wall visits. Run `python3 model.py`; it needs only the Python standard library.

`data/train.csv` contains 2022–23 and 2023–24 (467 dates), `data/validation.csv` contains 2024–25 (229 dates), and `data/test.csv` contains 2025–26 (228 dates). Each row has a date, academic year, recorded visit count, BC academic-break flag, and break type. The baseline uses **only the date's weekday**. The feature regression adds the break flag, an indicator for each break type with at least 5 training dates, visits on the date 364 days earlier (same weekday, about a year back, with an indicator when that date has no record), and the average of the previous 5 recorded dates. Neither model uses hours or closures. Features are computed in `model.py` from the existing columns; the CSV files are unchanged. See [results.md](results.md) for the scores.

The lag and rolling-average features use observed visits from earlier dates, so the feature regression is a **one-day-ahead** forecast: it assumes counts through the previous recorded date are known. Removed dates are skipped, so "previous 5" means the previous 5 retained dates, which can span a closure or the gap between academic years.

Cleaning: A dated log entry counts once if it has a check-in or check-out time; entries with neither time were excluded. Official BC academic calendars identified breaks. Zero-visit break dates and documented scheduled wall closures were removed; dates with recorded visits were retained even during breaks. Names and individual visit times are absent from the shared data.

**Limit:** Keeping a break date when visits were recorded uses the outcome to select dates. These scores describe the filtered sample and are not an unbiased estimate for forecasting every future calendar date. The test year was inspected during development, so its score is exploratory. A future evaluation needs a calendar of opening dates known in advance and a fresh held-out period.
