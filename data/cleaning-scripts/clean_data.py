#!/usr/bin/env python3
"""Run every cleaning step in order.

Start from the wall-use logs with --input-dir, or from existing sessions CSVs
(from combine_wall_use_logs.py) with --sessions. Run a step on its own to see
its full audit summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run(script: str, *args) -> None:
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                   check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--input-dir", type=Path, help="Folder with the wall-use logs")
    start.add_argument("--sessions", type=Path, nargs="+", help="Existing sessions CSV(s)")
    args = parser.parse_args()

    sessions = args.sessions
    if args.input_dir:
        sessions = [args.input_dir.expanduser() / "combined_wall_use_sessions.csv"]
        run("combine_wall_use_logs.py", "--input-dir", args.input_dir.expanduser(), "--output", sessions[0])
    run("build_data.py", "--source", *(path.expanduser() for path in sessions))
    run("build_calendar_cleaned.py")
    print("Done: updated data/daily_counts.csv and data/{train,validation,test}.csv")


if __name__ == "__main__":
    main()
