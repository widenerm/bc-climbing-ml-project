# BC climbing wall daily arrivals

An anonymized daily dataset and a weekday-only regression baseline for forecasting recorded wall visits. Run `python3 model.py`; it needs only the Python standard library.

`data/train.csv` contains 2022–23 and 2023–24 (467 dates), `data/validation.csv` contains 2024–25 (229 dates), and `data/test.csv` contains 2025–26 (228 dates). Each row has a date, academic year, recorded visit count, BC academic-break flag, and break type. The model uses **only the date's weekday**; it does not use hours, closures, or the break fields. See [results.md](results.md) for the initial scores.

Cleaning: A dated log entry counts once if it has a check-in or check-out time; entries with neither time were excluded. Official BC academic calendars identified breaks. Zero-visit break dates and documented scheduled wall closures were removed; dates with recorded visits were retained even during breaks. Names and individual visit times are absent from the shared data.

**Limit:** Keeping a break date when visits were recorded uses the outcome to select dates. These scores describe the filtered sample and are not an unbiased estimate for forecasting every future calendar date. The test year was inspected during development, so its score is exploratory. A future evaluation needs a calendar of opening dates known in advance and a fresh held-out period.
