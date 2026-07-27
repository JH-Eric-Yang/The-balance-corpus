#!/usr/bin/env python3
"""Convert Praat TextGrid files to plain CSV.

Reads one .TextGrid file or a directory of them (searched recursively) and
writes a flat CSV with one row per annotated interval:

    file, tier, interval_index, xmin, xmax, text

Both Praat text formats are supported: the "long" format (with
``item [1]:``/``intervals [1]:`` labels) and the "short" format (bare values),
which is the format used for the balance-corpus transcriptions. Only interval
tiers are exported; point tiers are skipped. No third-party packages are
required.

Usage:
    python textgrid_to_csv.py path/to/file.TextGrid
    python textgrid_to_csv.py path/to/transcriptions/ -o all_transcripts.csv
    python textgrid_to_csv.py file.TextGrid --keep-empty

By default intervals whose text is empty are omitted; pass --keep-empty to
include them (e.g. to recover silence intervals).
"""

import argparse
import csv
import re
import sys
from pathlib import Path


def _tokenize(text):
    """Yield the meaningful tokens of a TextGrid file, in order.

    Praat's short and long text formats carry the same values in the same
    order; the long format merely adds labels (``xmin = ``, ``intervals [1]:``)
    around them. Stripping labels and reading bare quoted strings and numbers
    therefore handles both. Quoted strings use doubled quotes ("") to escape
    embedded quotes.
    """
    # Bracketed indices (``item [1]:``, ``intervals [2]:``) exist only in the
    # long format and carry no data, so they are matched first and dropped.
    pattern = re.compile(
        r'\[\s*\d+\s*\]|"(?:[^"]|"")*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
    for match in pattern.finditer(text):
        token = match.group(0)
        if token.startswith('['):
            continue
        if token.startswith('"'):
            yield ("str", token[1:-1].replace('""', '"'))
        else:
            yield ("num", float(token))


def parse_textgrid(path):
    """Parse a TextGrid file into a list of tiers.

    Returns a list of dicts: {"name": str, "type": str, "intervals":
    [(xmin, xmax, text), ...]}. Point tiers are returned with "points"
    instead of "intervals".
    """
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    if raw.startswith("﻿"):
        raw = raw.lstrip("﻿")
    tokens = list(_tokenize(raw))

    # Expected prefix: "ooTextFile", "TextGrid", xmin, xmax, [<exists>,] size
    if len(tokens) < 5 or tokens[0][1] != "ooTextFile" or tokens[1][1] != "TextGrid":
        raise ValueError(f"{path}: not a Praat TextGrid text file")
    idx = 2
    idx += 2  # global xmin, xmax
    # Long format has the literal <exists> flag absorbed differently; both
    # formats next carry the tier count as the first number.
    while idx < len(tokens) and tokens[idx][0] != "num":
        idx += 1
    n_tiers = int(tokens[idx][1])
    idx += 1

    tiers = []
    for _ in range(n_tiers):
        tier_type = tokens[idx][1]
        tier_name = tokens[idx + 1][1]
        idx += 2
        idx += 2  # tier xmin, xmax
        count = int(tokens[idx][1])
        idx += 1
        if tier_type == "IntervalTier":
            intervals = []
            for _ in range(count):
                xmin = tokens[idx][1]
                xmax = tokens[idx + 1][1]
                text = tokens[idx + 2][1]
                intervals.append((xmin, xmax, text))
                idx += 3
            tiers.append({"name": tier_name, "type": tier_type,
                          "intervals": intervals})
        else:  # TextTier (point tier): time, mark pairs
            points = []
            for _ in range(count):
                points.append((tokens[idx][1], tokens[idx + 1][1]))
                idx += 2
            tiers.append({"name": tier_name, "type": tier_type,
                          "points": points})
    return tiers


def textgrid_rows(path, keep_empty=False):
    """Yield CSV rows (file, tier, interval_index, xmin, xmax, text)."""
    for tier in parse_textgrid(path):
        if tier["type"] != "IntervalTier":
            continue
        for i, (xmin, xmax, text) in enumerate(tier["intervals"], start=1):
            if text.strip() == "" and not keep_empty:
                continue
            yield [Path(path).name, tier["name"], i, xmin, xmax, text]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path,
                    help=".TextGrid file or directory to search recursively")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="output CSV path (default: <input>.csv next to the "
                         "input file, or textgrids.csv for a directory)")
    ap.add_argument("--keep-empty", action="store_true",
                    help="include intervals with empty text")
    args = ap.parse_args(argv)

    if args.input.is_dir():
        files = sorted(args.input.rglob("*.TextGrid"))
        default_out = args.input / "textgrids.csv"
    else:
        files = [args.input]
        default_out = args.input.with_suffix(".csv")
    if not files:
        sys.exit(f"No .TextGrid files found under {args.input}")

    out_path = args.output or default_out
    n_rows = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "tier", "interval_index",
                         "xmin", "xmax", "text"])
        for f in files:
            for row in textgrid_rows(f, keep_empty=args.keep_empty):
                writer.writerow(row)
                n_rows += 1
    print(f"Wrote {n_rows} intervals from {len(files)} file(s) to {out_path}")


if __name__ == "__main__":
    main()
