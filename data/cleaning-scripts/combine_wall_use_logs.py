#!/usr/bin/env python3
"""Combine the wall-use logs (workbooks and a CSV export) into one session-level CSV.

Workbooks need openpyxl (``python -m pip install openpyxl``). By default, reads the
named source files from ~/Downloads and writes beside them. Pass
``--input-dir`` and ``--output`` to use other locations, and ``--only`` to read
some of the sources.

Each output row is a source log row, with source file/sheet/row for audit.
Columns that a year did not record are blank. Date errors are preserved in
date_raw and quality_flags; no date or identity is silently corrected.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class Source:
    filename: str
    sheet: str
    first_row: int
    academic_year: str
    earliest: date
    latest: date
    columns: dict[str, int]  # one-based Excel columns


SOURCES = (
    Source(
        "Wall Use Log 2022 Fall.xlsx", "ALL", 2, "2022-2023",
        date(2022, 8, 1), date(2022, 12, 31),
        dict(online_waiver=1, first_name=2, last_name=3, date=4,
             check_in=5, check_out=6, duration=7),
    ),
    Source(
        "Wall Use Log 2023 Spring.xlsx", "Log", 7, "2022-2023",
        date(2023, 1, 1), date(2023, 5, 31),
        dict(date=1, full_name=2, check_in=3, check_out=4,
             duration=5, notes=6),
    ),
    Source(
        "Wall Use Log 2023-2024.xlsx", "Climbing Log", 8, "2023-2024",
        date(2023, 6, 1), date(2024, 5, 31),
        dict(date=1, full_name=2, signed_waiver_status=3, fusion_tap=4,
             check_in=5, check_out=6, duration=7, shoe_size=8,
             orientation_staff=9, notes=10),
    ),
    Source(
        "Wall Use Log 2024-2025.xlsx", "Climbing Log", 6, "2024-2025",
        date(2024, 6, 1), date(2025, 5, 31),
        dict(date=1, full_name=2, fusion_tap=3, borrowed_shoes=4,
             check_in=5, check_out=6, duration=7, orientation_staff=8,
             waiver_type=9, notes=10),
    ),
    Source(
        "01 Wall Use Log 2025-2026.xlsx", "Climbing Log", 6, "2025-2026",
        date(2025, 6, 1), date(2026, 5, 31),
        dict(secondary_date=2, date=5, full_name=6, fusion_tap=7,
             borrowed_shoes=8, check_in=9, check_out=10, duration=11,
             orientation_or_waiver_updated=12, notes=13),
    ),
    Source(
        "Copy of 01 Wall Use Log 2026-2027 - Climbing Log.csv", "Climbing Log", 11, "2026-2027",
        date(2026, 6, 1), date(2027, 5, 31),
        dict(date=7, full_name=8, fusion_tap=9, shoe_size=10, check_in=11,
             check_out=12, duration=13, notes=14),
    ),
)

FIELDS = (
    "source_file", "source_sheet", "source_row", "academic_year",
    "session_date", "date_raw", "secondary_date_raw", "date_in_expected_period",
    "calendar_year", "month", "weekday", "is_weekend",
    "full_name", "first_name", "last_name", "name_key",
    "check_in_time", "check_in_raw", "check_out_time", "check_out_raw",
    "recorded_duration_raw", "recorded_duration_seconds",
    "calculated_duration_seconds", "duration_seconds", "duration_minutes",
    "duration_source", "online_waiver", "signed_waiver_status",
    "waiver_type", "fusion_tap", "borrowed_shoes", "shoe_size",
    "orientation_staff", "orientation_or_waiver_updated", "notes",
    "quality_flags",
)


def cell(row: tuple, column: int | None):
    return row[column - 1] if column and column <= len(row) else None


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def parse_date(value, start_year: int | None = None) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        value = value.strip()
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
            try:
                return datetime.strptime(value, fmt).date()
            except ValueError:
                pass
        parts = value.split("/")
        if start_year and len(parts) == 2 and all(p.isdigit() for p in parts):
            # Year-less M/D dates: June to December fall in the academic year's first year.
            month, day = map(int, parts)
            try:
                return date(start_year if month >= 6 else start_year + 1, month, day)
            except ValueError:
                return None
    return None


def parse_time(value) -> time | None:
    if isinstance(value, datetime):
        return value.time()
    if isinstance(value, time):
        return value
    if isinstance(value, str):
        value = " ".join(value.replace("\u202f", " ").split())
        for fmt in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M", "%I:%M %p", "%I:%M:%S %p"):
            try:
                return datetime.strptime(value, fmt).time()
            except ValueError:
                pass
    return None


def duration_seconds(value) -> float | None:
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, time):
        return (value.hour * 3600 + value.minute * 60 + value.second
                + value.microsecond / 1_000_000)
    if isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
    return None


def clock_seconds(value: time) -> float:
    return (value.hour * 3600 + value.minute * 60 + value.second
            + value.microsecond / 1_000_000)


def number(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}".rstrip("0").rstrip(".")


def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", name)
    return re.sub(r"\s+", " ", name).strip().casefold()


def convert_row(source: Source, row_number: int, cells: tuple) -> dict | None:
    c = source.columns
    get = lambda field: cell(cells, c.get(field))
    first = get("first_name")
    last = get("last_name")
    original_name = get("full_name")
    if "first_name" in c:
        name = " ".join(v.strip() for v in (first, last) if isinstance(v, str) and v.strip())
    else:
        name = original_name.strip() if isinstance(original_name, str) else ""

    raw_date = get("date")
    raw_in = get("check_in")
    raw_out = get("check_out")
    raw_duration = get("duration")
    parsed_date = parse_date(raw_date, source.earliest.year)
    parsed_in = parse_time(raw_in)
    parsed_out = parse_time(raw_out)
    recorded = duration_seconds(raw_duration)

    # Formula-filled columns extend beyond the actual visit log in some files.
    # Keep incomplete visits when a dated row has a manually entered field.
    entered_fields = ("online_waiver", "signed_waiver_status", "waiver_type",
                      "fusion_tap", "borrowed_shoes", "shoe_size",
                      "orientation_staff", "orientation_or_waiver_updated")
    entered_detail = any(
        get(field) is True
        or (not isinstance(get(field), bool) and bool(as_text(get(field))))
        for field in entered_fields
    )
    if not name and not (parsed_date and (parsed_in or parsed_out or entered_detail)):
        return None

    flags = []
    in_period = bool(parsed_date and source.earliest <= parsed_date <= source.latest)
    if not parsed_date:
        flags.append("invalid_or_missing_date")
    elif not in_period:
        flags.append("date_outside_source_period")
    if not name:
        flags.append("missing_name")
    if original_name is not None and not isinstance(original_name, str):
        flags.append("nontext_name")
    if raw_in is not None and not parsed_in:
        flags.append("invalid_check_in")
    if raw_out is not None and not parsed_out:
        flags.append("invalid_check_out")

    calculated = None
    if parsed_in and parsed_out:
        calculated = clock_seconds(parsed_out) - clock_seconds(parsed_in)
        if calculated < 0:
            calculated += 86400
            flags.append("check_out_next_day_assumed")
        if calculated > 12 * 3600:
            calculated = None
            flags.append("implausible_clock_duration")
    if recorded is not None and (recorded < 0 or recorded > 12 * 3600):
        flags.append("implausible_recorded_duration")
    if recorded is not None and calculated is not None and abs(recorded - calculated) > 60:
        flags.append("duration_disagrees_with_times")

    if recorded is not None and 0 < recorded <= 12 * 3600:
        chosen, chosen_source = recorded, "recorded"
    elif calculated is not None:
        chosen, chosen_source = calculated, "calculated_from_times"
    else:
        chosen, chosen_source = None, ""
    if chosen is None:
        flags.append("missing_usable_duration")

    secondary = get("secondary_date")
    secondary_parsed = parse_date(secondary, source.earliest.year)
    if secondary is not None and secondary_parsed != parsed_date:
        flags.append("secondary_date_disagrees")

    # Bad source dates remain in date_raw, but do not feed calendar features.
    usable_date = parsed_date if in_period else None
    result = {field: "" for field in FIELDS}
    result.update(
        source_file=source.filename, source_sheet=source.sheet,
        source_row=row_number, academic_year=source.academic_year,
        session_date=usable_date.isoformat() if usable_date else "",
        date_raw=as_text(raw_date), secondary_date_raw=as_text(secondary),
        date_in_expected_period="true" if in_period else "false",
        calendar_year=usable_date.year if usable_date else "",
        month=usable_date.month if usable_date else "",
        weekday=usable_date.strftime("%A") if usable_date else "",
        is_weekend=("true" if usable_date.weekday() >= 5 else "false") if usable_date else "",
        full_name=name, first_name=as_text(first), last_name=as_text(last),
        name_key=normalize_name(name),
        check_in_time=parsed_in.isoformat() if parsed_in else "",
        check_in_raw=as_text(raw_in),
        check_out_time=parsed_out.isoformat() if parsed_out else "",
        check_out_raw=as_text(raw_out),
        recorded_duration_raw=as_text(raw_duration),
        recorded_duration_seconds=number(recorded),
        calculated_duration_seconds=number(calculated),
        duration_seconds=number(chosen),
        duration_minutes=number(chosen / 60 if chosen is not None else None),
        duration_source=chosen_source,
        online_waiver=as_text(get("online_waiver")),
        signed_waiver_status=as_text(get("signed_waiver_status")),
        waiver_type=as_text(get("waiver_type")),
        fusion_tap=as_text(get("fusion_tap")),
        borrowed_shoes=as_text(get("borrowed_shoes")),
        shoe_size=as_text(get("shoe_size")),
        orientation_staff=as_text(get("orientation_staff")),
        orientation_or_waiver_updated=as_text(get("orientation_or_waiver_updated")),
        notes=as_text(get("notes")), quality_flags=";".join(flags),
    )
    return result


def csv_value(text: str):
    """Map a CSV export cell to what openpyxl would return: None, a bool or stripped text."""
    text = text.strip()
    return {"": None, "TRUE": True, "FALSE": False}.get(text, text)


def read_rows(path: Path, sheet: str):
    """Yield every row of a source as a tuple of cell values."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                yield tuple(csv_value(value) for value in row)
        return
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        yield from workbook[sheet].values
    finally:
        workbook.close()


def combine(input_dir: Path, output: Path, only: list[str] | None = None) -> None:
    sources = [s for s in SOURCES if not only or s.filename in only]
    unknown = set(only or ()) - {s.filename for s in SOURCES}
    if unknown:
        raise ValueError("Not a listed source: " + ", ".join(sorted(unknown)))
    missing = [s.filename for s in sources if not (input_dir / s.filename).is_file()]
    if missing:
        raise FileNotFoundError("Missing source file(s): " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for source in sources:
            count = 0
            for row_number, cells in enumerate(read_rows(input_dir / source.filename, source.sheet), start=1):
                if row_number < source.first_row:
                    continue
                record = convert_row(source, row_number, cells)
                if record is not None:
                    writer.writerow(record)
                    count += 1
            total += count
            print(f"{source.filename}: {count:,} sessions")
    print(f"Wrote {total:,} sessions to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", nargs="+", metavar="FILE", help="Read only these source files")
    args = parser.parse_args()
    output = args.output or args.input_dir / "combined_wall_use_sessions.csv"
    combine(args.input_dir.expanduser(), output.expanduser(), args.only)


if __name__ == "__main__":
    main()
