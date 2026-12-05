#!/usr/bin/env python3
"""Aggregate the private wall log into identity-free daily demand splits."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path


FIELDS = ("date", "academic_year", "recorded_checkins")
SPLIT_YEARS = {
    "2022-2023": "train",
    "2023-2024": "train",
    "2024-2025": "validation",
    "2025-2026": "test",
}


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


def build(source: Path, destination: Path) -> dict:
    counts: Counter[date] = Counter()
    audit: Counter[str] = Counter()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"date_in_expected_period", "session_date", "check_in_time", "check_out_time"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Source must include {sorted(required)}")
        for row in reader:
            audit["source_rows"] += 1
            if row["date_in_expected_period"].strip().lower() != "true":
                audit["excluded_out_of_period_rows"] += 1
                continue
            day = parse_date(row["session_date"])
            if academic_year(day) not in SPLIT_YEARS:
                raise ValueError(f"Unexpected in-period date: {day}")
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
    if not counts:
        raise ValueError("No usable visit rows")

    destination.mkdir(parents=True, exist_ok=True)
    files = {name: (destination / f"{name}.csv").open("w", encoding="utf-8", newline="")
             for name in ("train", "validation", "test")}
    writers = {name: csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
               for name, stream in files.items()}
    for writer in writers.values():
        writer.writeheader()
    split_days = Counter()
    split_days_with_rows = Counter()
    try:
        day = min(counts)
        while day <= max(counts):
            year = academic_year(day)
            split = SPLIT_YEARS[year]
            writers[split].writerow({
                "date": day.isoformat(),
                "academic_year": year,
                "recorded_checkins": counts[day],
            })
            split_days[split] += 1
            if counts[day] > 0:
                split_days_with_rows[split] += 1
            day += timedelta(days=1)
    finally:
        for stream in files.values():
            stream.close()

    if sum(counts.values()) != audit["included_visit_rows"]:
        raise AssertionError("Daily counts do not reconcile to included source rows")
    manifest = {
        "unit": "calendar day",
        "target": "recorded_checkins (dated visit entries with at least one check-in or check-out time)",
        "date_min": min(counts).isoformat(),
        "date_max": max(counts).isoformat(),
        "source_audit": dict(audit),
        "split_calendar_days": dict(split_days),
        "split_days_with_rows": dict(split_days_with_rows),
        "zero_policy": "A date with no eligible timed visit entry has recorded_checkins=0. This may be a closure, a true zero, incomplete logging, or only excluded no-time entries.",
        "privacy": "Only date, academic year, and aggregate daily counts are exported; no person, session, or time fields.",
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="Private combined_wall_use_sessions.csv; keep it outside the repository")
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
