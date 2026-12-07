#!/usr/bin/env python3
"""Build calendar-cleaned daily splits from data/{train,validation,test}.csv.

Unlike build_break_filtered.py, no date is kept or removed because of its visit
count. Each academic-year date (first day of fall classes through the last spring
exam; summer excluded) is marked open or closed from published schedules:
closures read from the climbing wall and recreation center calendars from
2023-08-24, and before that (or where the calendar is silent) rules matching
the 2023-24 closures. Academic-break columns come from the catalog break
periods in build_break_filtered.py, so every date carries them, open or closed.
Writes cleaned-22-23-kept/ and cleaned-22-23-removed/ (2022-23 dropped from train).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, time, timedelta
import json
from pathlib import Path

from build_break_filtered import build_break_map


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
INPUT_FIELDS = ("date", "academic_year", "recorded_checkins")
OUTPUT_FIELDS = ("date", "academic_year", "open", "certain", "closure_reason", "recorded_checkins",
                 "academic_break", "break_types")
DOCUMENTED_FROM = date(2023, 8, 24)  # start of the wall calendar

# Public Google Calendars embedded on https://www.bc.edu/bc-web/offices/rec/about/hours.html,
# read on 2026-11-29.
CALENDARS = {
    "wall": "https://calendar.google.com/calendar/ical/c_1e111c7c4da9d62ae02ce91e4849e9d27c60ea7f49314d269efeb893045586d1%40group.calendar.google.com/public/basic.ics",
    "building": "https://calendar.google.com/calendar/ical/c_66067820d8c4a84134a07dfe68dac2880eb09e9c456d40cd2bfe8425daa37c7f%40group.calendar.google.com/public/basic.ics",
}
ACADEMIC_CALENDAR = "https://calendar.google.com/calendar/ical/bc.edu_s713lgtah4c7vkh0rgmct642gg%40group.calendar.google.com/public/basic.ics"
FOOTBALL_SOURCES = tuple(f"https://en.wikipedia.org/wiki/{y}_Boston_College_Eagles_football_team" for y in range(2022, 2026))

# First day of fall classes through the last spring exam day.
ACADEMIC_YEARS = (
    ("2022-2023", "train", "2022-08-29", "2023-05-16"),
    ("2023-2024", "train", "2023-08-28", "2024-05-14"),
    ("2024-2025", "validation", "2024-08-26", "2025-05-13"),
    ("2025-2026", "test", "2025-08-25", "2026-05-12"),
)

# Inclusive closure windows matching 2023-24, placed on each academic calendar.
# Earlier rows win where windows overlap.
RULE_CLOSURES = (
    ("2022-11-23", "2022-11-27", "thanksgiving"), ("2023-11-22", "2023-11-26", "thanksgiving"),
    ("2024-11-27", "2024-12-01", "thanksgiving"), ("2025-11-26", "2025-11-30", "thanksgiving"),
    ("2022-12-21", "2023-01-16", "winter_break"), ("2023-12-20", "2024-01-15", "winter_break"),
    ("2024-12-19", "2025-01-12", "winter_break"), ("2025-12-18", "2026-01-11", "winter_break"),
    ("2023-03-04", "2023-03-12", "spring_vacation"), ("2024-03-02", "2024-03-10", "spring_vacation"),
    ("2025-03-01", "2025-03-09", "spring_vacation"), ("2026-02-28", "2026-03-08", "spring_vacation"),
    ("2023-04-06", "2023-04-10", "easter"), ("2024-03-28", "2024-04-01", "easter"),
    ("2025-04-17", "2025-04-21", "easter"), ("2026-04-02", "2026-04-06", "easter"),
    ("2023-04-17", "2023-04-17", "patriots_day"), ("2024-04-15", "2024-04-15", "patriots_day"),
    ("2025-04-21", "2025-04-21", "patriots_day"), ("2026-04-20", "2026-04-20", "patriots_day"),
    ("2022-10-08", "2022-10-09", "fall_break_weekend"), ("2023-10-07", "2023-10-08", "fall_break_weekend"),
    ("2024-10-12", "2024-10-13", "fall_break_weekend"), ("2025-10-11", "2025-10-12", "fall_break_weekend"),
    ("2023-05-16", "2023-05-16", "last_exam_day"), ("2024-05-14", "2024-05-14", "last_exam_day"),
    ("2025-05-13", "2025-05-13", "last_exam_day"), ("2026-05-12", "2026-05-12", "last_exam_day"),
)

# Home games (Eastern kickoff). The building closes early for games before FOOTBALL_CUTOFF.
FOOTBALL_CUTOFF = time(16, 0)
FOOTBALL_HOME_GAMES = (
    ("2022-09-03", "12:00"), ("2022-09-17", "19:30"), ("2022-10-01", "12:00"),
    ("2022-10-08", "19:30"), ("2022-11-04", "19:00"), ("2022-11-26", "19:30"),
    ("2023-09-02", "12:00"), ("2023-09-09", "12:00"), ("2023-09-16", "12:00"),
    ("2023-09-30", "14:00"), ("2023-10-28", "12:00"), ("2023-11-11", "12:00"),
    ("2023-11-24", "12:00"), ("2024-09-07", "15:30"), ("2024-09-21", "20:00"),
    ("2024-09-28", "12:00"), ("2024-10-25", "19:30"), ("2024-11-09", "12:00"),
    ("2024-11-23", "12:00"), ("2024-11-30", "15:00"), ("2025-08-30", "14:00"),
    ("2025-09-27", "15:30"), ("2025-10-11", "19:30"), ("2025-10-18", "12:00"),
    ("2025-11-01", "15:30"), ("2025-11-08", "12:00"), ("2025-11-15", "15:30"),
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
)
# Dates the calendar is silent on; the rules decide them.
CALENDAR_GAPS = (("2024-01-04", "2024-01-15"), ("2025-12-07", "2025-12-07"))


def dates_inclusive(start: date, end: date):
    if end < start:
        raise ValueError(f"Backwards date range: {start}–{end}")
    while start <= end:
        yield start
        start += timedelta(days=1)


def expand(periods) -> set[date]:
    return {day for start, end in periods
            for day in dates_inclusive(date.fromisoformat(start), date.fromisoformat(end))}


def build_rule_map() -> dict[date, str]:
    by_date: dict[date, str] = {}
    for start, end, reason in RULE_CLOSURES:
        for day in expand([(start, end)]):
            by_date.setdefault(day, reason)
    for day, kickoff in FOOTBALL_HOME_GAMES:
        if time.fromisoformat(kickoff) < FOOTBALL_CUTOFF:
            by_date.setdefault(date.fromisoformat(day), "home_football")
    return by_date


def read_daily(source: Path) -> dict[date, int]:
    counts: dict[date, int] = {}
    for split in SPLITS:
        with (source / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not set(INPUT_FIELDS).issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing columns in {split}.csv")
            for row in reader:
                day = date.fromisoformat(row["date"])
                if day in counts:
                    raise ValueError(f"Duplicate date across splits: {day}")
                counts[day] = int(row["recorded_checkins"])
    # build_break_filtered.py removes only zero-visit dates, so a missing date had no visits.
    days = sorted(counts)
    return {day: counts.get(day, 0) for day in dates_inclusive(days[0], days[-1])}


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
    for year, _, start, end in ACADEMIC_YEARS[1:]:
        tally = Counter()
        for day in dates_inclusive(date.fromisoformat(start), date.fromisoformat(end)):
            if is_documented(day, gaps):
                actual, predicted = day in closed, day in rule_map
                tally["closures_caught" if actual and predicted else "closures_missed" if actual
                      else "open_marked_closed" if predicted else "open_kept"] += 1
        alignment[year] = dict(tally)
    return alignment


def write_split(path: Path, rows: list[dict]) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    }


def build(source: Path, destination: Path) -> dict:
    counts = read_daily(source)
    rule_map = build_rule_map()
    closed, gaps = expand(CALENDAR_CLOSED), expand(CALENDAR_GAPS)
    rows = label_dates(counts, rule_map, closed, gaps, build_break_map())

    variants = {"cleaned-22-23-kept": rows,
                "cleaned-22-23-removed": {**rows, "train": [r for r in rows["train"] if r["academic_year"] != "2022-2023"]}}
    audit = {folder: {split: write_split(destination / folder / f"{split}.csv", variant[split]) for split in SPLITS}
             for folder, variant in variants.items()}

    in_scope = {r["date"] for split in SPLITS for r in rows[split]}
    out_of_scope_visits = sum(n for day, n in counts.items() if day.isoformat() not in in_scope)
    if sum(r["recorded_checkins"] for split in SPLITS for r in rows[split]) + out_of_scope_visits != sum(counts.values()):
        raise AssertionError("Visits do not reconcile to the daily source")
    manifest = {
        "policy": "Keep every academic-year date; mark it open or closed from published schedules, never from visit counts. Train and score on open = yes only.",
        "scope": "First day of fall classes through the last spring exam day; summer is excluded because the wall opens mostly by request.",
        "status_sources": "Wall and recreation center calendars from 2023-08-24 (certain = yes); RULE_CLOSURES and home football before 16:00 elsewhere (certain = no).",
        "calendar_sources": CALENDARS,
        "academic_calendar_source": ACADEMIC_CALENDAR,
        "football_sources": FOOTBALL_SOURCES,
        "warning": "CALENDAR_CLOSED is a snapshot of the calendars read on 2026-11-29. 2022-23 status is inferred and misses some closures.",
        "rule_alignment_with_calendar": rule_alignment(rule_map, closed, gaps),
        "split_audit": audit,
        "out_of_scope_dates": len(counts) - len(in_scope),
        "out_of_scope_visits": out_of_scope_visits,
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent,
                        help="train/validation/test CSVs written by build_break_filtered.py")
    parser.add_argument("--destination", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
