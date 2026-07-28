#!/usr/bin/env python3
"""Restore exact per-trial timestamps for every corpus group from PsychoPy .psydat.

For each of the 30 groups in Corpus/ (the cleaned corpus), this:
  1. Copies the group's raw .psydat from the T7 drive into psydat_collected/.
  2. Restores the ExperimentHandler from the .psydat (psydat_reader, no PsychoPy
     dependency) and reads, per game trial:
        - trial START  = target_word_text.started (p1 clue-giver) /
                         target_word_text_2.started (p2 clue-giver)  -- word onset
        - duration     = key_resp_2.rt (p1) / key_resp_9.rt (p2)     -- guess time
        - trial END    = target_word_text*.stopped if the trial timed out (~60 s),
                         else START + rt
     and the experiment-clock zero extraInfo['expStart'] (absolute, UTC).
  3. Converts to absolute UTC wall-clock: trial_start = expStart + start_rel, etc.
  4. Joins to Corpus/metadata.csv on (pair_id, target_word) -- target_word is unique
     within a group -- to attach the authoritative trial_number / clue-giver fields
     and the audio filename, and cross-checks abs_end against the audio filename's
     END timestamp (independent recorder clock) as a validation residual.

All session dates are Jan-Mar 2025, before UK BST (2025-03-30), so local == UTC and
the naive audio-filename timestamps are treated as UTC.

Output: trial_timestamps_all_groups.csv (one row per trial per group). Idempotent.
"""

from __future__ import annotations

import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from psydat_reader import get_entries, get_extra_info, load_psydat

REPO = Path(__file__).resolve().parent
T7 = Path("/Volumes/T7/data_condition_pair_with_board")
CORPUS_META = REPO / "Corpus" / "metadata.csv"
COLLECT_DIR = REPO / "psydat_collected"
OUT = REPO / "trial_timestamps_all_groups.csv"

BLOCKS = ["practice_block_1", "practice_block_2", "p1_b1", "p2_b1", "p1_b2", "p2_b2"]
AUDIO_TS_RE = re.compile(r"_(\d{8})_(\d{6})_")


def parse_expstart(s: str) -> datetime:
    # e.g. "2025-01-13 15h17.07.020853 +0000"
    return datetime.strptime(s.strip(), "%Y-%m-%d %Hh%M.%S.%f %z")


def audio_end_dt(fn) -> datetime | None:
    m = AUDIO_TS_RE.search(str(fn))
    if not m:
        return None
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    )


def num(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def block_of(entry) -> str | None:
    for bk in BLOCKS:
        if num(entry.get(f"{bk}.thisN")) is not None:
            return bk
    return None


def iso(dt: datetime | None) -> str | None:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if dt else None


def extract_group(group: str, meta: pd.DataFrame) -> tuple[list[dict], str]:
    psydats = sorted((T7 / group).glob("*.psydat"))
    if not psydats:
        return [], "NO .psydat on T7"
    pf = psydats[0]
    COLLECT_DIR.mkdir(exist_ok=True)
    shutil.copy2(pf, COLLECT_DIR / pf.name)

    handler = load_psydat(pf)
    ei = get_extra_info(handler)
    expstart = parse_expstart(ei["expStart"])

    gmeta = meta[meta["pair_id"] == group]
    word2row = {
        str(r["target_word"]).strip().lower(): r for _, r in gmeta.iterrows()
    }

    rows: list[dict] = []
    for e in get_entries(handler):
        if not hasattr(e, "get"):
            continue
        word = e.get("target_word")
        if not isinstance(word, str) or not word.strip():
            continue
        s1 = num(e.get("target_word_text.started"))
        s2 = num(e.get("target_word_text_2.started"))
        if s1 is None and s2 is None:
            continue
        if s1 is not None:
            side, start = "p1", s1
            rt = num(e.get("key_resp_2.rt"))
            stop = num(e.get("target_word_text.stopped"))
        else:
            side, start = "p2", s2
            rt = num(e.get("key_resp_9.rt"))
            stop = num(e.get("target_word_text_2.stopped"))

        if stop is not None:
            end, end_src = stop, "stopped(timeout)"
        elif rt is not None:
            end, end_src = start + rt, "start+rt"
        else:
            end, end_src = None, "none"

        abs_start = expstart + timedelta(seconds=start)
        abs_end = expstart + timedelta(seconds=end) if end is not None else None

        m = word2row.get(word.strip().lower())
        if m is not None:
            trial_number = m.get("trial_number")
            audio_fn = m.get("audio_file_name")
            clue_giver_id = m.get("clue_giver_id")
            clue_giver_condition = m.get("clue_giver_condition")
            in_corpus = True
        else:
            trial_number = audio_fn = clue_giver_id = clue_giver_condition = None
            in_corpus = False

        a_end = audio_end_dt(audio_fn) if audio_fn else None
        resid = (abs_end - a_end).total_seconds() if (abs_end and a_end) else None

        rows.append(
            {
                "group_name": group,
                "trial_number": int(trial_number) if pd.notna(trial_number) else None,
                "target_word": word,
                "clue_giver_side": side,
                "clue_giver_id": clue_giver_id,
                "clue_giver_condition": clue_giver_condition,
                "block": block_of(e),
                "in_corpus": in_corpus,
                "expStart_utc": iso(expstart),
                "start_rel_s": round(start, 3),
                "end_rel_s": round(end, 3) if end is not None else None,
                "duration_s": round(end - start, 3) if end is not None else None,
                "trial_start_utc": iso(abs_start),
                "trial_end_utc": iso(abs_end),
                "end_source": end_src,
                "audio_file_name": audio_fn,
                "audio_end_utc": iso(a_end),
                "end_minus_audioend_s": round(resid, 2) if resid is not None else None,
            }
        )
    return rows, "ok"


def main() -> int:
    if not T7.is_dir():
        print(f"T7 drive not mounted at {T7} -- abort.", file=sys.stderr)
        return 1
    meta = pd.read_csv(CORPUS_META, low_memory=False)
    groups = sorted(meta["pair_id"].unique())

    all_rows: list[dict] = []
    status: dict[str, str] = {}
    for g in groups:
        rows, st = extract_group(g, meta)
        status[g] = st
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows).sort_values(
        ["group_name", "trial_number"], na_position="last"
    )
    df.to_csv(OUT, index=False)

    ok = [g for g, s in status.items() if s == "ok"]
    skipped = {g: s for g, s in status.items() if s != "ok"}
    corpus_rows = df[df["in_corpus"]]
    resid = corpus_rows["end_minus_audioend_s"].dropna()

    print(f"Wrote {OUT.name}: {len(df)} trial rows, {df['group_name'].nunique()} groups")
    print(f"Collected .psydat: {len(ok)}/{len(groups)} groups -> {COLLECT_DIR.name}/")
    if skipped:
        print(f"Groups without .psydat: {skipped}")
    print(f"In-corpus trials: {len(corpus_rows)}   matched-to-audio: {len(resid)}")
    print("\nClock cross-check  end_minus_audioend_s (abs_end vs audio filename END):")
    print(f"  min={resid.min():.2f}  median={resid.median():.2f}  "
          f"mean={resid.mean():.2f}  max={resid.max():.2f}  std={resid.std():.2f}")
    print(f"  within +-3 s: {(resid.abs() <= 3).mean()*100:.1f}%   "
          f"within +-5 s: {(resid.abs() <= 5).mean()*100:.1f}%")
    big = corpus_rows[corpus_rows["end_minus_audioend_s"].abs() > 5]
    if len(big):
        print(f"\n  {len(big)} trials with |residual| > 5 s:")
        for _, r in big.sort_values("end_minus_audioend_s", key=abs, ascending=False).head(15).iterrows():
            print(f"    {r['group_name']} t{r['trial_number']:>2} {r['target_word']:12} "
                  f"resid={r['end_minus_audioend_s']:+.1f}s end_src={r['end_source']}")
    # corpus trials present per group vs metadata
    print("\nCoverage (psydat in-corpus trials / corpus metadata trials):")
    for g in ok:
        n_meta = int((meta["pair_id"] == g).sum())
        n_got = int(((corpus_rows["group_name"] == g)).sum())
        flag = "" if n_got == n_meta else "  <-- MISMATCH"
        if flag:
            print(f"  {g}: {n_got}/{n_meta}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
