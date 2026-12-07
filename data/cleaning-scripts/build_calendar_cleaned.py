#!/usr/bin/env python3
"""Build the train/validation/test splits from data/daily_counts.csv.

No date is kept or removed because of its visit count. Each academic-year date
(first day of fall classes through the last spring exam; summer excluded) is
marked open or closed from published schedules: closures read from the climbing
wall and recreation center calendars, which start 2023-08-24, and where the
calendars are silent, rules matching the 2023-24 closures. Academic-break
columns come from the catalog break periods, so every date carries them, open
or closed. 2022-23 is left out because no calendar covers it.
Writes data/train.csv (2023-25), data/validation.csv (2025-26) and data/test.csv (fall 2026).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
SPLITS = ("train", "validation", "test")
INPUT_FIELDS = ("date", "academic_year", "recorded_checkins")
OUTPUT_FIELDS = ("date", "academic_year", "open", "certain", "closure_reason", "recorded_checkins",
                 "academic_break", "break_types")
DOCUMENTED_FROM = date(2023, 8, 24)  # start of the wall calendar

# Public Google Calendars embedded on https://www.bc.edu/bc-web/offices/rec/about/hours.html,
# read on 2026-11-29 and again for fall 2026 on 2026-12-07.
CALENDARS = {
    "wall": "https://calendar.google.com/calendar/ical/c_1e111c7c4da9d62ae02ce91e4849e9d27c60ea7f49314d269efeb893045586d1%40group.calendar.google.com/public/basic.ics",
    "building": "https://calendar.google.com/calendar/ical/c_66067820d8c4a84134a07dfe68dac2880eb09e9c456d40cd2bfe8425daa37c7f%40group.calendar.google.com/public/basic.ics",
}
ACADEMIC_CALENDAR = "https://calendar.google.com/calendar/ical/bc.edu_s713lgtah4c7vkh0rgmct642gg%40group.calendar.google.com/public/basic.ics"

# Academic-calendar sections of BC's university catalogs; 2026-27 uses the registrar's calendar.
CATALOGS = {
    "2023-24": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC-2023-2024-University-Catalog.pdf#page=7448",
    "2024-25": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC-2024-25-University-Catalog.pdf#page=7106",
    "2025-26": "https://ccc.bc.edu/content/dam/bc1/offices/student-services/catalog/BC_2025-2026_University_Catalog.pdf#page=6685",
    "2026-27": ACADEMIC_CALENDAR,
}

# Inclusive undergraduate recess/holiday windows (short recesses include adjoining weekends).
# These are school breaks, not claims that the wall was closed.
BREAK_PERIODS = (
    ("2023-09-04", "2023-09-04", "labor_day", "2023-24"),
    ("2023-10-06", "2023-10-09", "fall_break", "2023-24"),
    ("2023-11-22", "2023-11-26", "thanksgiving", "2023-24"),
    ("2023-12-21", "2024-01-15", "winter_break", "2023-24"),
    ("2024-01-15", "2024-01-15", "mlk_day", "2023-24"),
    ("2024-03-02", "2024-03-10", "spring_vacation", "2023-24"),
    ("2024-03-28", "2024-04-01", "easter", "2023-24"),
    ("2024-04-15", "2024-04-15", "patriots_day", "2023-24"),
    ("2024-09-02", "2024-09-02", "labor_day", "2024-25"),
    ("2024-10-12", "2024-10-15", "fall_break", "2024-25"),
    ("2024-11-27", "2024-12-01", "thanksgiving", "2024-25"),
    ("2024-12-20", "2025-01-12", "winter_break", "2024-25"),
    ("2025-01-20", "2025-01-20", "mlk_day", "2024-25"),
    ("2025-03-01", "2025-03-09", "spring_vacation", "2024-25"),
    ("2025-04-17", "2025-04-21", "easter", "2024-25"),
    ("2025-04-21", "2025-04-21", "patriots_day", "2024-25"),
    ("2025-09-01", "2025-09-01", "labor_day", "2025-26"),
    ("2025-10-11", "2025-10-14", "fall_break", "2025-26"),
    ("2025-11-26", "2025-11-30", "thanksgiving", "2025-26"),
    ("2025-12-19", "2026-01-11", "winter_break", "2025-26"),
    ("2026-01-19", "2026-01-19", "mlk_day", "2025-26"),
    ("2026-02-28", "2026-03-08", "spring_vacation", "2025-26"),
    ("2026-04-02", "2026-04-06", "easter", "2025-26"),
    ("2026-04-20", "2026-04-20", "patriots_day", "2025-26"),
    ("2026-09-07", "2026-09-07", "labor_day", "2026-27"),
    ("2026-10-10", "2026-10-12", "fall_break", "2026-27"),
    ("2026-11-25", "2026-11-29", "thanksgiving", "2026-27"),
)

# First day of fall classes through the last spring exam day; fall 2026 ends at the last fully logged day.
ACADEMIC_YEARS = (
    ("2023-2024", "train", "2023-08-28", "2024-05-14"),
    ("2024-2025", "train", "2024-08-26", "2025-05-13"),
    ("2025-2026", "validation", "2025-08-25", "2026-05-12"),
    ("2026-2027", "test", "2026-08-31", "2026-12-06"),
)

# Inclusive closure windows matching 2023-24, placed on each academic calendar.
# Earlier rows win where windows overlap.
RULE_CLOSURES = (
    ("2023-11-22", "2023-11-26", "thanksgiving"), ("2024-11-27", "2024-12-01", "thanksgiving"),
    ("2025-11-26", "2025-11-30", "thanksgiving"), ("2026-11-25", "2026-11-29", "thanksgiving"),
    ("2023-12-20", "2024-01-15", "winter_break"), ("2024-12-19", "2025-01-12", "winter_break"),
    ("2025-12-18", "2026-01-11", "winter_break"),
    ("2024-03-02", "2024-03-10", "spring_vacation"), ("2025-03-01", "2025-03-09", "spring_vacation"),
    ("2026-02-28", "2026-03-08", "spring_vacation"),
    ("2024-03-28", "2024-04-01", "easter"), ("2025-04-17", "2025-04-21", "easter"),
    ("2026-04-02", "2026-04-06", "easter"),
    ("2024-04-15", "2024-04-15", "patriots_day"), ("2025-04-21", "2025-04-21", "patriots_day"),
    ("2026-04-20", "2026-04-20", "patriots_day"),
    ("2023-10-07", "2023-10-08", "fall_break_weekend"), ("2024-10-12", "2024-10-13", "fall_break_weekend"),
    ("2025-10-11", "2025-10-12", "fall_break_weekend"), ("2026-10-10", "2026-10-11", "fall_break_weekend"),
    ("2024-05-14", "2024-05-14", "last_exam_day"), ("2025-05-13", "2025-05-13", "last_exam_day"),
    ("2026-05-12", "2026-05-12", "last_exam_day"),
)

# Academic-year dates the wall or building calendar shows closed.
CALENDAR_CLOSED = (
    ("2023-09-02", "2023-09-03"), ("2023-09-09", "2023-09-09"), ("2023-09-16", "2023-09-16"),
    ("2023-09-22", "2023-09-22"), ("2023-09-30", "2023-09-30"), ("2023-10-07", "2023-10-08"),
    ("2023-10-28", "2023-10-28"), ("2023-11-11", "2023-11-11"), ("2023-11-22", "2023-11-26"),
    ("2023-12-20", "2024-01-03"), ("2024-03-02", "2024-03-10"), ("2024-03-29", "2024-04-01"),
    ("2024-04-15", "2024-04-15"), ("2024-04-28", "2024-04-28"), ("2024-05-14", "2024-05-14"),
    ("2024-08-31", "2024-08-31"), ("2024-09-07", "2024-09-07"), ("2024-09-14", "2024-09-14"),
    ("2024-09-21", "2024-09-21"), ("2024-09-28", "2024-09-28"), ("2024-10-05", "2024-10-05"),
    ("2024-10-12", "2024-10-15"), ("2024-11-09", "2024-11-09"), ("2024-11-23", "2024-11-23"),
    ("2024-11-25", "2024-12-01"), ("2024-12-16", "2025-01-13"), ("2025-01-20", "2025-01-20"),
    ("2025-03-01", "2025-03-07"), ("2025-04-17", "2025-04-21"), ("2025-08-30", "2025-09-01"),
    ("2025-09-14", "2025-09-15"), ("2025-09-27", "2025-09-28"), ("2025-10-05", "2025-10-05"),
    ("2025-10-11", "2025-10-14"), ("2025-10-18", "2025-10-19"), ("2025-10-26", "2025-10-26"),
    ("2025-11-01", "2025-11-02"), ("2025-11-08", "2025-11-09"), ("2025-11-15", "2025-11-16"),
    ("2025-11-23", "2025-11-23"), ("2025-11-26", "2025-11-30"), ("2025-12-13", "2025-12-13"),
    ("2025-12-17", "2026-01-11"), ("2026-02-23", "2026-02-23"), ("2026-02-28", "2026-03-08"),
    ("2026-03-28", "2026-03-28"), ("2026-04-02", "2026-04-06"), ("2026-04-19", "2026-04-20"),
    ("2026-05-11", "2026-05-12"),
    # Fall 2026: every weekend except the 2026-11-14 competition, plus Labor Day, 2026-10-16 and Thanksgiving.
    ("2026-09-05", "2026-09-07"), ("2026-09-12", "2026-09-13"), ("2026-09-19", "2026-09-20"),
    ("2026-09-26", "2026-09-27"), ("2026-10-03", "2026-10-04"), ("2026-10-10", "2026-10-11"),
    ("2026-10-16", "2026-10-18"), ("2026-10-24", "2026-10-25"), ("2026-10-31", "2026-11-01"),
    ("2026-11-07", "2026-11-08"), ("2026-11-15", "2026-11-15"), ("2026-11-21", "2026-11-22"),
    ("2026-11-25", "2026-11-29"), ("2026-12-05", "2026-12-06"),
)
# Dates the calendar is silent on; the rules decide them.
CALENDAR_GAPS = (("2024-01-04", "2024-01-15"), ("2025-12-07", "2025-12-07"), ("2026-09-08", "2026-09-11"))


def dates_inclusive(start: date, end: date):
    if end < start:
        raise ValueError(f"Backwards date range: {start}–{end}")
    while start <= end:
        yield start
        start += timedelta(days=1)


def expand(periods) -> set[date]:
    return {day for start, end in periods
            for day in dates_inclusive(date.fromisoformat(start), date.fromisoformat(end))}


def build_break_map() -> dict[date, tuple[str, ...]]:
    by_date: defaultdict[date, set[str]] = defaultdict(set)
    for start, end, kind, catalog in BREAK_PERIODS:
        if catalog not in CATALOGS:
            raise ValueError(f"No source for {catalog}")
        for day in expand([(start, end)]):
            by_date[day].add(kind)
    return {day: tuple(sorted(kinds)) for day, kinds in by_date.items()}


def build_rule_map() -> dict[date, str]:
    by_date: dict[date, str] = {}
    for start, end, reason in RULE_CLOSURES:
        for day in expand([(start, end)]):
            by_date.setdefault(day, reason)
    return by_date


def read_daily(path: Path) -> dict[date, int]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != INPUT_FIELDS:
            raise ValueError(f"Unexpected columns in {path.name}")
        counts = {date.fromisoformat(row["date"]): int(row["recorded_checkins"]) for row in reader}
    days = sorted(counts)
    if not days or len(days) != (days[-1] - days[0]).days + 1:
        raise ValueError(f"{path.name} must list every date once")
    return counts


def is_documented(day: date, gaps: set[date]) -> bool:
    return day >= DOCUMENTED_FROM and day not in gaps


def label_dates(counts: dict[date, int], rule_map: dict[date, str], closed: set[date],
                gaps: set[date], break_map: dict[date, tuple[str, ...]]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for year, split, start, end in ACADEMIC_YEARS:
        for day in dates_inclusive(date.fromisoformat(start), date.fromisoformat(end)):
            if day not in counts:
                raise ValueError(f"No daily count for {day}")
            documented = is_documented(day, gaps)
            if documented:
                reason = "calendar" if day in closed else ""
            else:
                reason = rule_map.get(day, "")
            rows[split].append({
                "date": day.isoformat(), "academic_year": year, "open": "no" if reason else "yes",
                "certain": "yes" if documented else "no", "closure_reason": reason,
                "recorded_checkins": counts[day],
                "academic_break": int(day in break_map), "break_types": "|".join(break_map.get(day, ())),
            })
    return rows


def rule_alignment(rule_map: dict[date, str], closed: set[date], gaps: set[date]) -> dict:
    alignment = {}
    for year, _, start, end in ACADEMIC_YEARS:
        tally = Counter()
        for day in dates_inclusive(date.fromisoformat(start), date.fromisoformat(end)):
            if is_documented(day, gaps):
                actual, predicted = day in closed, day in rule_map
                tally["closures_caught" if actual and predicted else "closures_missed" if actual
                      else "open_marked_closed" if predicted else "open_kept"] += 1
        alignment[year] = dict(tally)
    return alignment


def write_split(path: Path, rows: list[dict]) -> dict[str, int]:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    open_rows = [r for r in rows if r["open"] == "yes"]
    return {
        "academic_year_dates": len(rows),
        "open_dates": len(open_rows),
        "open_zero_dates": sum(r["recorded_checkins"] == 0 for r in open_rows),
        "closed_dates": len(rows) - len(open_rows),
        "closed_dates_with_visits": sum(r["open"] == "no" and r["recorded_checkins"] > 0 for r in rows),
        "rule_based_dates": sum(r["certain"] == "no" for r in rows),
        "visits": sum(r["recorded_checkins"] for r in rows),
    }


def build(source: Path, destination: Path) -> dict:
    counts = read_daily(source)
    rule_map = build_rule_map()
    closed, gaps = expand(CALENDAR_CLOSED), expand(CALENDAR_GAPS)
    rows = label_dates(counts, rule_map, closed, gaps, build_break_map())
    destination.mkdir(parents=True, exist_ok=True)
    audit = {split: write_split(destination / f"{split}.csv", rows[split]) for split in SPLITS}

    in_scope = sum(len(rows[split]) for split in SPLITS)
    return {
        "policy": "Keep every academic-year date; mark it open or closed from published schedules, never from visit counts. Train and score on open = yes only.",
        "scope": "First day of fall classes through the last spring exam day, 2023-24 onward; summer is excluded because the wall opens mostly by request. Fall 2026 ends at the last fully logged day.",
        "status_sources": "Wall and recreation center calendars (certain = yes); RULE_CLOSURES on calendar gaps (certain = no).",
        "calendar_sources": CALENDARS,
        "academic_calendar_source": ACADEMIC_CALENDAR,
        "catalog_sources": CATALOGS,
        "warning": "CALENDAR_CLOSED is a snapshot of the calendars read on 2026-11-29 (through spring 2026) and 2026-12-07 (fall 2026).",
        "rule_alignment_with_calendar": rule_alignment(rule_map, closed, gaps),
        "split_audit": audit,
        "out_of_scope_dates": len(counts) - in_scope,
        "out_of_scope_visits": sum(counts.values()) - sum(a["visits"] for a in audit.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "daily_counts.csv",
                        help="Daily counts written by build_data.py")
    parser.add_argument("--destination", type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
