#!/usr/bin/env python3
"""Build the per-trial gyroscope CSV windowed by the camera (recorder-clock) start time.

This is the script behind the released gyroscope.csv (its output was promoted to
the corpus after validation; in the released file the `group_name` column is
named `pair_id`).

Window per trial = [cam_start, cam_start + audio_duration], where:
  - cam_start      = ms-precise recording start of the clue-giver's cam01
                     (column `cam1` in recording_start_times_corpus.csv) — the
                     reference channel for the trial media, as described in the
                     Data Descriptor.
  - audio_duration = WAV duration (from the AV-sync ffprobe cache), so the
                     gyroscope segment covers the same span as the trial's
                     audio and video.

The raw IMU log (data_gyroscope/<group>/*.txt) is sliced to exactly this window on its
wall-clock (the IMU clock has been shown to ~match the recorder clock). No padding is
applied: every emitted sample lies inside the nominal clip span [cam_start, end].

Writes gyroscope_camerastart.csv at the repo root. Read-only on raw inputs. Idempotent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
REC = REPO / "recording_start_times_corpus.csv"
DUR = REPO / "Scripts" / "technical_validation_outputs" / "av_sync" / "av_durations.csv"
GYRO_DATA = REPO / "data_gyroscope"
OUT = REPO / "gyroscope_camerastart.csv"
DROP_COLS = ["DeviceName", "Version()"]
# Use the clue-giver's cam01 start (source cam1, per mapping clue_giver cam01 <- cam1) as the
# audio/recording start anchor, rather than the 4-camera median.
START_CAM = "cam1"
# No padding: the slice is exactly the nominal clip span [cam_start, cam_start + audio_duration].
PAD_S = 0.0


def _pad(s: str) -> str:
    d, t = s.split(" ", 1)
    y, mo, dd = d.split("-")
    h, mi, sec = t.split(":")
    return f"{int(y):04d}-{int(mo):02d}-{int(dd):02d} {int(h):02d}:{int(mi):02d}:{sec}"


def load_gyro(group: str) -> pd.DataFrame | None:
    folder = GYRO_DATA / group
    txts = list(folder.glob("*.txt")) if folder.is_dir() else []
    if len(txts) != 1:
        return None
    df = pd.read_csv(txts[0], sep="\t")
    df["time"] = pd.to_datetime(df["time"].map(_pad), format="%Y-%m-%d %H:%M:%S.%f")
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def main() -> int:
    if not REC.is_file() or not DUR.is_file():
        print("Missing recording_start_times_corpus.csv or av_durations.csv — abort.", file=sys.stderr)
        return 1

    rec = pd.read_csv(REC)
    rec["cam_start"] = pd.to_datetime(rec[START_CAM])   # clue-giver cam01 start
    rec["pair"] = rec["pair"].astype(str)

    dur = pd.read_csv(DUR)
    dur["pair"] = dur["pair_id"].astype(str)
    dur["trial_number"] = dur["trial_number"].astype(int)

    df = rec[["pair", "trial_number", "cam_start"]].merge(
        dur[["pair", "trial_number", "dur_audio"]], on=["pair", "trial_number"], how="left")
    df["end"] = df["cam_start"] + pd.to_timedelta(df["dur_audio"], unit="s")

    parts, no_dur, empty = [], [], []
    for group, gdf in df.groupby("pair"):
        gyro = load_gyro(group)
        if gyro is None:
            continue
        pad = pd.Timedelta(seconds=PAD_S)
        for _, r in gdf.iterrows():
            if pd.isna(r["dur_audio"]):
                no_dur.append((group, int(r["trial_number"])))
                continue
            slc = gyro[(gyro["time"] >= r["cam_start"] - pad) & (gyro["time"] <= r["end"] + pad)].copy()
            if slc.empty:
                empty.append((group, int(r["trial_number"])))
                continue
            slc.insert(0, "trial_number", int(r["trial_number"]))
            slc.insert(0, "group_name", group)
            slc["timing_source"] = "camera_start"
            parts.append(slc)

    if not parts:
        print("No data — abort.", file=sys.stderr)
        return 1
    out = pd.concat(parts, ignore_index=True)
    out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3]
    # column order: ids, timing_source, time, sensors
    sensors = [c for c in out.columns if c not in ("group_name", "trial_number", "timing_source", "time")]
    out = out[["group_name", "trial_number", "timing_source", "time"] + sensors]
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT.name}  ({len(out):,} rows, {out.groupby(['group_name','trial_number']).ngroups} trials)")
    print(f"  trials with no audio duration: {len(no_dur)}")
    print(f"  trials with empty slice:       {len(empty)}")
    for g, n in empty[:10]:
        print(f"    {g} trial {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
