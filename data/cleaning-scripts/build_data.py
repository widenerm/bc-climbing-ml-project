#!/usr/bin/env python3
"""Aggregate the private wall log into identity-free daily visit counts (data/daily_counts.csv)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path


FIELDS = ("date", "academic_year", "recorded_checkins")


def parse_date(value: str) -> date:
    for fmt in ("%Y-%m-%d", "%m/%d/%y", "%m/%d/%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date: {value!r}")


def academic_year(day: date) -> str:
    start = day.year if day.month >= 6 else day.year - 1
    return f"{start}-{start + 1}"


def build(sources: list[Path], destination: Path) -> dict:
    counts: Counter[date] = Counter()
    audit: Counter[str] = Counter()
    seen_files: set[str] = set()
    for source in sources:
        count_rows(source, counts, audit, seen_files)
    if not counts:
        raise ValueError("No usable visit rows")

    destination.parent.mkdir(parents=True, exist_ok=True)
    days_with_rows = Counter()
    calendar_days = Counter()
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        day = min(counts)
        while day <= max(counts):
            year = academic_year(day)
            writer.writerow({"date": day.isoformat(), "academic_year": year, "recorded_checkins": counts[day]})
            calendar_days[year] += 1
            days_with_rows[year] += counts[day] > 0
            day += timedelta(days=1)

    if sum(counts.values()) != audit["included_visit_rows"]:
        raise AssertionError("Daily counts do not reconcile to included source rows")
    return {
        "unit": "calendar day",
        "target": "recorded_checkins (dated visit entries with at least one check-in or check-out time)",
        "date_min": min(counts).isoformat(),
        "date_max": max(counts).isoformat(),
        "source_audit": dict(audit),
        "calendar_days": dict(calendar_days),
        "days_with_rows": dict(days_with_rows),
        "zero_policy": "A date with no eligible timed visit entry has recorded_checkins=0. This may be a closure, a true zero, incomplete logging, or only excluded no-time entries.",
        "privacy": "Only date, academic year, and aggregate daily counts are exported; no person, session, or time fields.",
    }


def count_rows(source: Path, counts: Counter, audit: Counter, seen_files: set[str]) -> None:
    """Add one sessions CSV's timed, in-period visit rows to the daily counts."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"source_file", "academic_year", "date_in_expected_period", "session_date",
                    "check_in_time", "check_out_time"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Source must include {sorted(required)}")
        files = set()
        for row in reader:
            files.add(row["source_file"])
            audit["source_rows"] += 1
            if row["date_in_expected_period"].strip().lower() != "true":
                audit["excluded_out_of_period_rows"] += 1
                continue
            day = parse_date(row["session_date"])
            if academic_year(day) != row["academic_year"]:
                raise ValueError(f"In-period date {day} outside {row['academic_year']}")
            check_in = bool(row["check_in_time"].strip())
            check_out = bool(row["check_out_time"].strip())
            if not check_in and not check_out:
                audit["excluded_no_time_rows"] += 1
                continue
            counts[day] += 1
            audit["included_visit_rows"] += 1
            if check_in and not check_out:
                audit["included_check_in_only_rows"] += 1
            elif check_out and not check_in:
                audit["included_check_out_only_rows"] += 1
            else:
                audit["included_both_times_rows"] += 1
    if files & seen_files:
        raise ValueError(f"Log(s) in more than one sessions CSV: {sorted(files & seen_files)}")
    seen_files |= files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, nargs="+",
                        help="Private sessions CSV(s) from combine_wall_use_logs.py; keep them outside the repository")
    parser.add_argument("--destination", type=Path,
                        default=Path(__file__).resolve().parent.parent / "daily_counts.csv")
    args = parser.parse_args()
    print(json.dumps(build([s.expanduser() for s in args.source], args.destination), indent=2))


if __name__ == "__main__":
    main()
