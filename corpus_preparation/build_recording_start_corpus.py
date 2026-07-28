#!/usr/bin/env python3
"""Filter recording_start_times.csv down to just the 1200 corpus trials.

recording_start_times.csv holds ms-precise per-camera (cam0..cam5) recording start times
for every recorded routine across 94 pairs and several session conditions. The released
corpus is the 30 `condition_pair_with_board` pairs, real trials only (trial_number 12-54).
Here `routine_number` == corpus `trial_number`, so we keep rows where:

    condition == "condition_pair_with_board"
    pair       in the 30 corpus pairs
    routine_number in that pair's corpus trial_numbers (>= 12)

Warm-up routines (routine_number 0/1, which have duplicate keys) are dropped automatically
since corpus trial_numbers start at 12. Each corpus trial then maps to exactly one row.
We join Corpus/metadata.csv to add trial_number / target_word / clue_giver_condition and to
assert full 1:1 coverage.

Writes recording_start_times_corpus.csv at the repo root (NOT under Corpus/). Read-only on
all inputs. Idempotent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
REC = REPO / "recording_start_times.csv"
META = REPO / "Corpus" / "metadata.csv"
OUT = REPO / "recording_start_times_corpus.csv"
BOARD = "condition_pair_with_board"


def main() -> int:
    if not REC.is_file() or not META.is_file():
        print("Missing recording_start_times.csv or Corpus/metadata.csv — abort.", file=sys.stderr)
        return 1

    rec = pd.read_csv(REC)
    rec["pair"] = rec["pair"].astype(str)
    rec["trial_number"] = rec["routine_number"].astype(int)

    meta = pd.read_csv(META, dtype=str)
    meta["trial_number"] = meta["trial_number"].astype(int)
    corpus_keys = set(zip(meta["pair_id"], meta["trial_number"]))

    # keep board-condition rows whose (pair, routine_number) is a corpus trial
    rec = rec[rec["condition"] == BOARD].copy()
    rec["key"] = list(zip(rec["pair"], rec["trial_number"]))
    sub = rec[rec["key"].isin(corpus_keys)].copy()

    # sanity: each corpus trial maps to exactly one row
    dup = sub.duplicated(["pair", "trial_number"]).sum()
    if dup:
        print(f"WARNING: {dup} duplicate corpus keys after filtering", file=sys.stderr)

    # join corpus labels for clarity / joinability
    lab = meta[["pair_id", "trial_number", "target_word", "clue_giver_condition",
                "audio_file_name"]].rename(columns={"pair_id": "pair"})
    out = sub.merge(lab, on=["pair", "trial_number"], how="left")

    missing = corpus_keys - set(zip(out["pair"], out["trial_number"]))

    cols = ["pair", "trial_number", "target_word", "clue_giver_condition",
            "condition", "participant_order", "routine_number", "trial_index",
            "trial_start_time", "cam0", "cam1", "cam2", "cam3", "cam4", "cam5",
            "n_cameras", "cam_spread_ms", "audio_file_name"]
    out = out[cols].sort_values(["pair", "trial_number"]).reset_index(drop=True)
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT.name}")
    print(f"  corpus trials expected: {len(corpus_keys)}")
    print(f"  rows written:           {len(out)}")
    print(f"  duplicate keys:         {dup}")
    print(f"  corpus trials missing a recording row: {len(missing)}")
    if missing:
        for k in sorted(missing)[:20]:
            print(f"    {k}")
    print(f"  pairs: {out['pair'].nunique()}   trial_number range: {out['trial_number'].min()}-{out['trial_number'].max()}")
    print(f"  cam_spread_ms: median={out['cam_spread_ms'].median():.1f}ms  max={out['cam_spread_ms'].max():.1f}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
