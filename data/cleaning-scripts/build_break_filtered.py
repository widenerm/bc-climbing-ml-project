#!/usr/bin/env python3
"""Build exploratory break-filtered daily splits from the aggregate calendar CSVs.

BC catalog dates define school recesses, not actual wall closures. Per the team rule,
remove a recess date only when its recorded visit count is zero. Also remove dates
explicitly scheduled closed in the supplied wall/shift documents. Never use this
filtered sample to claim a blind, all-calendar-day forecasting result.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
DESTINATION = SOURCE  # filtered in place
SPLITS = ("train", "validation", "test")
INPUT_FIELDS = ("date", "academic_year", "recorded_checkins")
OUTPUT_FIELDS = (*INPUT_FIELDS, "academic_break", "break_types")

# Official academic-calendar dates come from the academic-calendar sections of
# BC's university catalogs. Each year lists fall/spring class starts, holidays,
# vacation, and final exam ends. For short recesses, include adjoining weekends;
# winter/summer begin after the last exam day and end before the next class start.
CATALOGS = {
    "2022-23": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/2022-2023_BC-University-Catalog.pdf#page=7211",
    "2023-24": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC-2023-2024-University-Catalog.pdf#page=7448",
    "2024-25": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC-2024-25-University-Catalog.pdf#page=7106",
    "2025-26": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC_2025-2026_University_Catalog.pdf#page=6685",
}

# Inclusive dates. These are undergraduate academic recess/holiday windows,
# not claims that the Rec Center or wall was closed.
BREAK_PERIODS = (
    ("2022-09-05", "2022-09-05", "labor_day", "2022-23"),
    ("2022-10-07", "2022-10-10", "fall_break", "2022-23"),
    ("2022-11-23", "2022-11-27", "thanksgiving", "2022-23"),
    ("2022-12-22", "2023-01-16", "winter_break", "2022-23"),
    ("2023-01-16", "2023-01-16", "mlk_day", "2022-23"),
    ("2023-03-04", "2023-03-12", "spring_vacation", "2022-23"),
    ("2023-04-06", "2023-04-10", "easter", "2022-23"),
    ("2023-04-17", "2023-04-17", "patriots_day", "2022-23"),
    ("2023-05-17", "2023-08-27", "summer_break", "2022-23"),
    ("2023-09-04", "2023-09-04", "labor_day", "2023-24"),
    ("2023-10-06", "2023-10-09", "fall_break", "2023-24"),
    ("2023-11-22", "2023-11-26", "thanksgiving", "2023-24"),
    ("2023-12-21", "2024-01-15", "winter_break", "2023-24"),
    ("2024-01-15", "2024-01-15", "mlk_day", "2023-24"),
    ("2024-03-02", "2024-03-10", "spring_vacation", "2023-24"),
    ("2024-03-28", "2024-04-01", "easter", "2023-24"),
    ("2024-04-15", "2024-04-15", "patriots_day", "2023-24"),
    ("2024-05-15", "2024-08-25", "summer_break", "2023-24"),
    ("2024-09-02", "2024-09-02", "labor_day", "2024-25"),
    ("2024-10-12", "2024-10-15", "fall_break", "2024-25"),
    ("2024-11-27", "2024-12-01", "thanksgiving", "2024-25"),
    ("2024-12-20", "2025-01-12", "winter_break", "2024-25"),
    ("2025-01-20", "2025-01-20", "mlk_day", "2024-25"),
    ("2025-03-01", "2025-03-09", "spring_vacation", "2024-25"),
    ("2025-04-17", "2025-04-21", "easter", "2024-25"),
    ("2025-04-21", "2025-04-21", "patriots_day", "2024-25"),
    ("2025-05-14", "2025-08-24", "summer_break", "2024-25"),
    ("2025-09-01", "2025-09-01", "labor_day", "2025-26"),
    ("2025-10-11", "2025-10-14", "fall_break", "2025-26"),
    ("2025-11-26", "2025-11-30", "thanksgiving", "2025-26"),
    ("2025-12-19", "2026-01-11", "winter_break", "2025-26"),
    ("2026-01-19", "2026-01-19", "mlk_day", "2025-26"),
    ("2026-02-28", "2026-03-08", "spring_vacation", "2025-26"),
    ("2026-04-02", "2026-04-06", "easter", "2025-26"),
    ("2026-04-20", "2026-04-20", "patriots_day", "2025-26"),
    ("2026-05-13", "2026-05-21", "summer_break", "2025-26"),
)

# These dates have explicit wall or wall-shift closure language. OA-office-only
# closure dates are deliberately excluded from this set.
CLOSED_PERIODS = (
    ("2024-08-31", "2024-08-31", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-09-07", "2024-09-07", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-09-14", "2024-09-14", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-09-21", "2024-09-21", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-09-28", "2024-09-28", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-10-05", "2024-10-05", "Wall + Desk Hours Fall 2024.docx"),
    ("2024-10-12", "2024-10-15", "Wall + Desk Hours Fall 2024.docx"),
    ("2025-01-20", "2025-01-20", "Spring 2024 First Two Weeks Shift Signup.xlsx"),
    ("2025-04-20", "2025-04-20", "Wall + Desk Hours Spring 2025.docx"),
    ("2025-08-30", "2025-09-01", "First Two Weeks Shift Signup (Fall 2025).xlsx"),
    ("2026-03-02", "2026-03-06", "Staffing Schedule Spring 2026.docx"),
)


def dates_inclusive(start: str, end: str):
    day = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < day:
        raise ValueError(f"Backwards date range: {start}–{end}")
    while day <= last:
        yield day
        day += timedelta(days=1)


def build_break_map() -> dict[date, tuple[str, ...]]:
    by_date: defaultdict[date, set[str]] = defaultdict(set)
    for start, end, kind, catalog in BREAK_PERIODS:
        if catalog not in CATALOGS:
            raise ValueError(f"No source for {catalog}")
        for day in dates_inclusive(start, end):
            by_date[day].add(kind)
    return {day: tuple(sorted(kinds)) for day, kinds in by_date.items()}


def build_closure_map() -> dict[date, tuple[str, ...]]:
    by_date: defaultdict[date, set[str]] = defaultdict(set)
    for start, end, source in CLOSED_PERIODS:
        for day in dates_inclusive(start, end):
            by_date[day].add(source)
    return {day: tuple(sorted(sources)) for day, sources in by_date.items()}


def read_split(name: str) -> list[dict[str, str]]:
    with (SOURCE / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != INPUT_FIELDS:
            raise ValueError(f"Unexpected columns in {name}.csv")
        rows = list(reader)
    days = [date.fromisoformat(row["date"]) for row in rows]
    if not days or days != sorted(set(days)):
        raise ValueError(f"Missing, duplicate, or unordered dates in {name}.csv")
    for row, day in zip(rows, days):
        expected_year = f"{day.year if day.month >= 6 else day.year - 1}-{day.year + 1 if day.month >= 6 else day.year}"
        if row["academic_year"] != expected_year:
            raise ValueError(f"Incorrect academic year on {day}")
    return rows


def build() -> dict:
    break_map = build_break_map()
    closure_map = build_closure_map()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    audit: dict[str, dict] = {}
    excluded: list[dict[str, str | int]] = []
    seen: set[date] = set()

    for split in SPLITS:
        rows = read_split(split)
        kept: list[dict[str, str | int]] = []
        counts: Counter[str] = Counter()
        for row in rows:
            day = date.fromisoformat(row["date"])
            if day in seen:
                raise ValueError(f"Duplicate date across splits: {day}")
            seen.add(day)
            count = int(row["recorded_checkins"])
            if count < 0:
                raise ValueError(f"Negative visit count on {day}")
            kinds = break_map.get(day, ())
            closure_sources = closure_map.get(day, ())
            if closure_sources and count:
                raise ValueError(f"Scheduled closure conflicts with {count} visits on {day}")
            output_row = {
                **row,
                "academic_break": int(bool(kinds)),
                "break_types": "|".join(kinds),
            }
            counts["source_dates"] += 1
            counts["source_visits"] += count
            if (kinds or closure_sources) and count == 0:
                reason = "break_and_scheduled_closure" if kinds and closure_sources else (
                    "academic_break_zero" if kinds else "scheduled_closure_zero")
                excluded.append({
                    **output_row,
                    "split": split,
                    "exclusion_reason": reason,
                    "closure_source": "|".join(closure_sources),
                })
                counts[reason] += 1
                counts["excluded_dates"] += 1
            else:
                kept.append(output_row)
                counts["kept_dates"] += 1
                counts["kept_visits"] += count
                if kinds and count > 0:
                    counts["kept_positive_break_dates"] += 1

        with (DESTINATION / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)
        if counts["source_visits"] != counts["kept_visits"]:
            raise AssertionError("Filtering changed the number of recorded visits")
        audit[split] = dict(counts)

    if not set(closure_map).issubset(seen):
        raise ValueError("A documented closure lies outside the source date range")

    manifest = {
        "policy": "Exclude school-break dates with zero recorded visits and explicit scheduled wall closures with zero visits; retain every date with a recorded visit.",
        "break_definition": "Official BC undergraduate vacation/holiday days, adjoining weekends for short recesses, and intersession/summer dates from the day after final exams through the day before next classes begin. Study days and examination days are retained unless they fall in another listed break.",
        "warning": "Break dates with visits are selected using the outcome. This dataset supports only an exploratory conditional sample evaluation, not a deployable all-date forecast or unbiased open-day demand evaluation.",
        "catalog_sources": CATALOGS,
        "scheduled_closure_sources": sorted({source for _, _, source in CLOSED_PERIODS}),
        "split_audit": audit,
        "total_source_dates": sum(a["source_dates"] for a in audit.values()),
        "total_kept_dates": sum(a["kept_dates"] for a in audit.values()),
        "total_excluded_dates": len(excluded),
        "total_kept_visits": sum(a["kept_visits"] for a in audit.values()),
    }
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
