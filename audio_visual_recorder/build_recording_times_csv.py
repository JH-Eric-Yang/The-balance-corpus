"""
Scan recorded camera .avi files and build a CSV of each camera's start-recording
time, one row per trial (recording session).

Filename format produced by multi_cameras_recorder.py:
    cam{N}_{participantOrder}_{routine}_{YYYYMMDD}_{HHMMSS}_{ms}.avi
e.g.
    cam1_100_200_0_20250113_101418_235.avi

The timestamp encoded in the filename is when that camera's VideoWriter was
created, i.e. the moment recording started for that camera.

Layout scanned:
    <base>/data_<condition>/<participantPair>/cam*_*.avi

Usage:
    python build_recording_times_csv.py [base_dir] [-o out.csv] [--gap SECONDS]

    base_dir  directory containing the data_* folders (default: parent of this
              script, i.e. the Program folder)
    --gap     max seconds between two files for them to count as the same trial
              (default 10)
"""

import os
import csv
import argparse
from datetime import datetime


def parse_filename(path):
    """Return a dict of parsed fields, or None if the name doesn't match."""
    name = os.path.splitext(os.path.basename(path))[0]
    tokens = name.split("_")
    # need at least: cam, <>=1 participant token, routine, date, time, ms
    if len(tokens) < 6 or not tokens[0].lower().startswith("cam"):
        return None

    ms, tt, dd, routine = tokens[-1], tokens[-2], tokens[-3], tokens[-4]
    camera = tokens[0][3:]                       # strip "cam"
    participant = "_".join(tokens[1:-4])         # everything between cam and routine

    try:
        dt = datetime.strptime(f"{dd}_{tt}_{ms}", "%Y%m%d_%H%M%S_%f")
    except ValueError:
        return None

    # condition = the data_<condition> ancestor folder; pair = immediate parent
    pair = os.path.basename(os.path.dirname(path))
    cond_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
    condition = cond_dir[len("data_"):] if cond_dir.startswith("data_") else cond_dir

    return {
        "condition": condition,
        "pair": pair,
        "participant": participant,
        "routine": routine,
        "camera": camera,
        "dt": dt,
        "filename": os.path.basename(path),
    }


def collect_files(base):
    records = []
    for root, _dirs, files in os.walk(base):
        for f in files:
            if not f.lower().endswith(".avi"):
                continue
            rec = parse_filename(os.path.join(root, f))
            if rec is not None:
                records.append(rec)
    return records


def cluster_into_trials(records, gap_seconds):
    """Group records that belong to the same recording session.

    Key = (condition, pair, participant, routine). Within a key, files are
    sorted by time and split wherever the gap between consecutive files exceeds
    `gap_seconds` (handles the same routine being recorded more than once).
    """
    groups = {}
    for r in records:
        key = (r["condition"], r["pair"], r["participant"], r["routine"])
        groups.setdefault(key, []).append(r)

    trials = []
    for key, recs in groups.items():
        recs.sort(key=lambda r: r["dt"])
        cluster = [recs[0]]
        for prev, cur in zip(recs, recs[1:]):
            if (cur["dt"] - prev["dt"]).total_seconds() > gap_seconds:
                trials.append((key, cluster))
                cluster = []
            cluster.append(cur)
        trials.append((key, cluster))
    return trials


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_base = os.path.dirname(here)  # the Program folder

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", nargs="?", default=default_base,
                    help="directory containing the data_* folders")
    ap.add_argument("-o", "--out", default=None,
                    help="output CSV path (default: <base>/recording_start_times.csv)")
    ap.add_argument("--gap", type=float, default=10.0,
                    help="max seconds between files in the same trial (default 10)")
    args = ap.parse_args()

    out_path = args.out or os.path.join(args.base, "recording_start_times.csv")

    records = collect_files(args.base)
    if not records:
        print(f"No camera .avi files found under: {args.base}")
        return

    cameras = sorted({r["camera"] for r in records}, key=lambda c: int(c) if c.isdigit() else c)
    cam_cols = [f"cam{c}" for c in cameras]

    trials = cluster_into_trials(records, args.gap)
    # order trials chronologically within each pair
    trials.sort(key=lambda t: (t[0][0], t[0][1], min(r["dt"] for r in t[1])))

    fmt = "%Y-%m-%d %H:%M:%S.%f"

    def fmt_dt(dt):
        return dt.strftime(fmt)[:-3]  # trim microseconds to milliseconds

    rows = []
    trial_counter = {}
    for key, cluster in trials:
        condition, pair, participant, routine = key
        per_cam = {}
        for r in cluster:
            # if a camera somehow appears twice in a cluster, keep the earliest
            if r["camera"] not in per_cam or r["dt"] < per_cam[r["camera"]]["dt"]:
                per_cam[r["camera"]] = r

        starts = [r["dt"] for r in per_cam.values()]
        trial_start = min(starts)
        spread_ms = (max(starts) - min(starts)).total_seconds() * 1000.0

        pair_key = (condition, pair)
        trial_counter[pair_key] = trial_counter.get(pair_key, 0) + 1

        row = {
            "condition": condition,
            "pair": pair,
            "participant_order": participant,
            "routine_number": routine,
            "trial_index": trial_counter[pair_key],
            "trial_start_time": fmt_dt(trial_start),
            "n_cameras": len(per_cam),
            "cam_spread_ms": f"{spread_ms:.1f}",
        }
        for c in cameras:
            row[f"cam{c}"] = fmt_dt(per_cam[c]["dt"]) if c in per_cam else ""
        rows.append(row)

    fieldnames = (["condition", "pair", "participant_order", "routine_number",
                   "trial_index", "trial_start_time"] + cam_cols +
                  ["n_cameras", "cam_spread_ms"])

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Parsed {len(records)} files into {len(rows)} trials.")
    print(f"Cameras found: {', '.join(cam_cols)}")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
