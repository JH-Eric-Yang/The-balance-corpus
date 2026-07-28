#!/usr/bin/env python3
"""Cross-modality + metadata alignment check for the BMC corpus.

Verifies that audio / video / gyroscope / transcription data are mutually consistent
and that all of them agree with Corpus/metadata.csv (the source of truth for the 1200
real trials). Practice/warm-up trials (trial_number < 12) exist on disk for some
modalities but are intentionally absent from metadata — they are reported separately,
not as errors.

Checks
  A. metadata integrity: 1200 rows, unique (pair_id, trial_number); each filename column
     embeds group/trial/target_word/condition matching the row; the recording timestamp
     is identical across that row's audio/video/textgrid filenames.
  B. metadata -> disk: every real trial's audio (1), videos (4 cams), textgrid (1) exist,
     and gyroscope.csv has samples for it.
  C. disk -> metadata: every real-trial file on disk is referenced by metadata; leftovers
     are classified as practice (trial<12, OK) or UNEXPECTED (problem). Same for gyro keys.
  D. temporal alignment: per trial, gyro spans the audio window [end-dur, end]; and each
     of the 4 videos' duration matches the audio duration within tolerance (ffprobe).

Report-only: writes corpus_alignment_report.csv (per-trial) and prints a summary.
Exits 0 unless inputs are missing. Idempotent.
"""

from __future__ import annotations

import re
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
C = REPO / "Corpus"
META = C / "metadata.csv"
GYRO = C / "gyroscope.csv"
AUDIO_DIR = C / "audios"
VIDEO_DIR = C / "videos"
TG_DIR = C / "transcriptions"
OUT = REPO / "corpus_alignment_report.csv"

MIN_REAL_TRIAL = 12
VIDEO_DUR_TOL_S = 1.0   # |video_dur - audio_dur| above this is flagged
GYRO_EDGE_TOL_S = 0.5   # head/tail gap above this is flagged

VIDEO_COLS = ["video_clue_giver_cam01", "video_clue_giver_cam02",
              "video_guesser_cam01", "video_guesser_cam02"]
ROLE_DIR = {"clue_giver": "clue_giver", "guesser": "guesser"}

# trial number is the 3rd underscore token in every filename schema
TRIAL_TOK = re.compile(r"^\d+_\d+_(\d+)_")
# timestamp = YYYYMMDD_HHMMSS appearing in the filename
STAMP_RE = re.compile(r"(\d{8}_\d{6})")


def trial_of(name: str) -> int | None:
    m = TRIAL_TOK.match(name)
    return int(m.group(1)) if m else None


def stamp_of(name: str) -> str | None:
    m = STAMP_RE.search(name)
    return m.group(1) if m else None


def wav_dur(p: Path) -> float | None:
    try:
        with wave.open(str(p), "rb") as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return None


def video_dur(p: Path) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nokey=1:noprint_wrappers=1", str(p)],
            capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return None


def main() -> int:
    for p in (META, GYRO, AUDIO_DIR, VIDEO_DIR, TG_DIR):
        if not p.exists():
            print(f"Missing {p} — abort.", file=sys.stderr)
            return 1

    meta = pd.read_csv(META, dtype=str)
    n_meta = len(meta)
    issues: list[str] = []

    # ---- A. metadata integrity ----
    dup = meta.duplicated(["pair_id", "trial_number"]).sum()
    if dup:
        issues.append(f"{dup} duplicate (pair_id, trial_number) rows in metadata")

    field_mismatch = []
    stamp_mismatch = []
    for _, r in meta.iterrows():
        tag = f"{r['pair_id']}_{r['trial_number']}_"
        word_cond = f"_{r['target_word']}_{r['clue_giver_condition']}"
        names = [r["audio_file_name"], r["textgrid_file_name"], *[r[c] for c in VIDEO_COLS]]
        for nm in names:
            if not str(nm).startswith(tag) or word_cond not in str(nm):
                field_mismatch.append((r["pair_id"], r["trial_number"], nm))
        stamps = {stamp_of(str(nm)) for nm in names}
        if len(stamps) != 1 or None in stamps:
            stamp_mismatch.append((r["pair_id"], r["trial_number"], stamps))

    # ---- B/D. metadata -> disk presence + temporal alignment ----
    rows = []
    gyro = pd.read_csv(GYRO, usecols=["group_name", "trial_number", "time"])
    gyro["time"] = pd.to_datetime(gyro["time"], format="ISO8601")
    gyro_keys = set(zip(gyro["group_name"], gyro["trial_number"].astype(int)))
    gyro_span = gyro.groupby(["group_name", "trial_number"])["time"].agg(["min", "max"])

    # camera (recorder-clock) start per trial — the window the gyro is actually built on
    cam_start = {}
    rec_csv = REPO / "recording_start_times_corpus.csv"
    if rec_csv.is_file():
        rdf = pd.read_csv(rec_csv)
        rdf["cam1"] = pd.to_datetime(rdf["cam1"])
        for _, rr in rdf.iterrows():
            cam_start[(str(rr["pair"]), int(rr["trial_number"]))] = rr["cam1"]

    # gather video duration jobs
    vid_jobs = {}
    for _, r in meta.iterrows():
        pid = r["pair_id"]
        for col in VIDEO_COLS:
            role = "clue_giver" if "clue_giver" in col else "guesser"
            vid_jobs[(pid, r["trial_number"], col)] = VIDEO_DIR / pid / role / r[col]
    with ThreadPoolExecutor(max_workers=8) as ex:
        vid_durs = dict(zip(vid_jobs.keys(), ex.map(video_dur, vid_jobs.values())))

    for _, r in meta.iterrows():
        pid, tn = r["pair_id"], int(r["trial_number"])
        rec = {"pair_id": pid, "trial_number": tn}

        ap = AUDIO_DIR / pid / r["audio_file_name"]
        rec["audio_exists"] = ap.is_file()
        adur = wav_dur(ap) if ap.is_file() else None
        rec["audio_dur_s"] = adur

        miss_v = []
        vdiffs = []
        for col in VIDEO_COLS:
            role = "clue_giver" if "clue_giver" in col else "guesser"
            vp = VIDEO_DIR / pid / role / r[col]
            if not vp.is_file():
                miss_v.append(col)
            else:
                d = vid_durs.get((pid, r["trial_number"], col))
                if d is not None and adur is not None:
                    vdiffs.append(abs(d - adur))
        rec["videos_present"] = 4 - len(miss_v)
        rec["max_video_audio_dur_diff_s"] = max(vdiffs) if vdiffs else float("nan")

        tg = TG_DIR / pid / r["textgrid_file_name"]
        rec["textgrid_exists"] = tg.is_file()

        rec["gyro_present"] = (pid, tn) in gyro_keys
        cs = cam_start.get((pid, tn))
        if rec["gyro_present"] and adur is not None and cs is not None:
            gmin, gmax = gyro_span.loc[(pid, tn)]
            # gyro is built on the camera-start window [cam_start, cam_start + audio_dur]
            a_start = cs
            a_end = cs + pd.Timedelta(seconds=adur)
            rec["gyro_head_gap_s"] = (gmin - a_start).total_seconds()
            rec["gyro_tail_gap_s"] = (a_end - gmax).total_seconds()
        else:
            rec["gyro_head_gap_s"] = float("nan")
            rec["gyro_tail_gap_s"] = float("nan")
        rows.append(rec)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT, index=False)

    # ---- C. disk -> metadata (orphans, with practice classification) ----
    def scan(paths, ref_names):
        real_orphan, practice = [], []
        for p in paths:
            if p.name in ref_names:
                continue
            t = trial_of(p.name)
            # practice/warm-up files: "preparation_*" prefix, or a sub-real trial number
            is_practice = p.name.startswith("preparation_") or (t is not None and t < MIN_REAL_TRIAL)
            (practice if is_practice else real_orphan).append(p.name)
        return real_orphan, practice

    audio_ref = set(meta["audio_file_name"])
    tg_ref = set(meta["textgrid_file_name"])
    vid_ref = set(pd.concat([meta[c] for c in VIDEO_COLS]))

    ao, ap_ = scan(AUDIO_DIR.glob("*/*.wav"), audio_ref)
    vo, vp_ = scan(VIDEO_DIR.glob("*/*/*.mp4"), vid_ref)
    to, tp_ = scan(TG_DIR.glob("*/*.TextGrid"), tg_ref)
    gyro_orphans = gyro_keys - set(zip(meta["pair_id"], meta["trial_number"].astype(int)))

    # ---- summary ----
    def pct(n, d=n_meta):
        return f"{n}/{d}"

    print("=" * 64)
    print("BMC corpus alignment check")
    print("=" * 64)
    print(f"metadata.csv rows (real trials): {n_meta}")
    print(f"  duplicate keys:                {dup}")
    print(f"  filename field mismatches:     {len(field_mismatch)}")
    print(f"  cross-modality timestamp mismatches: {len(stamp_mismatch)}")

    print("\n-- B. every metadata trial present in each modality --")
    print(f"  audio present:        {pct(int(rep.audio_exists.sum()))}")
    print(f"  all 4 videos present: {pct(int((rep.videos_present == 4).sum()))}  "
          f"(total video files matched: {int(rep.videos_present.sum())}/{4*n_meta})")
    print(f"  textgrid present:     {pct(int(rep.textgrid_exists.sum()))}")
    print(f"  gyroscope present:    {pct(int(rep.gyro_present.sum()))}")

    print("\n-- C. disk files not in metadata (practice = OK, orphan = problem) --")
    print(f"  audio:  practice={len(ap_):>4}  UNEXPECTED orphan={len(ao)}")
    print(f"  video:  practice={len(vp_):>4}  UNEXPECTED orphan={len(vo)}")
    print(f"  textgrid:practice={len(tp_):>4}  UNEXPECTED orphan={len(to)}")
    print(f"  gyro keys not in metadata: {len(gyro_orphans)}")

    print("\n-- D. temporal alignment --")
    gok = rep.dropna(subset=["gyro_head_gap_s"])
    # gyroscope.csv is padded ±1s, so gyro normally extends BEFORE the nominal start and
    # AFTER the nominal end (negative gaps = over-coverage = good). Flag only UNDER-coverage:
    # gyro starting after the nominal start, or ending before the nominal end.
    gflag = gok[(gok.gyro_head_gap_s > GYRO_EDGE_TOL_S)
                | (gok.gyro_tail_gap_s > GYRO_EDGE_TOL_S)]
    print(f"  gyro covers nominal [end-dur,end]: worst late-start={gok.gyro_head_gap_s.max():.2f}s "
          f"worst early-stop={gok.gyro_tail_gap_s.max():.2f}s  -> {len(gflag)} trials under-covered >{GYRO_EDGE_TOL_S}s")
    print(f"  (median head margin={-gok.gyro_head_gap_s.median():.2f}s, "
          f"tail margin={-gok.gyro_tail_gap_s.median():.2f}s from ±1s padding)")
    vok = rep.dropna(subset=["max_video_audio_dur_diff_s"])
    vflag = vok[vok.max_video_audio_dur_diff_s > VIDEO_DUR_TOL_S]
    print(f"  video vs audio duration: median max-diff={vok.max_video_audio_dur_diff_s.median():.3f}s  "
          f"worst={vok.max_video_audio_dur_diff_s.max():.2f}s  -> {len(vflag)} trials off >{VIDEO_DUR_TOL_S}s")

    # detail dumps for any real problems
    def dump(label, items, k=10):
        if items:
            print(f"\n  {label} ({len(items)}):")
            for it in list(items)[:k]:
                print(f"    {it}")
            if len(items) > k:
                print(f"    ... +{len(items)-k} more")

    dump("filename field mismatches", field_mismatch)
    dump("timestamp mismatches", stamp_mismatch)
    dump("UNEXPECTED audio orphans", ao)
    dump("UNEXPECTED video orphans", vo)
    dump("UNEXPECTED textgrid orphans", to)
    dump("gyro keys not in metadata", sorted(gyro_orphans))
    if len(vflag):
        print(f"\n  video/audio duration mismatches >{VIDEO_DUR_TOL_S}s "
              f"(top 10 by diff):")
        for _, r in vflag.nlargest(10, "max_video_audio_dur_diff_s").iterrows():
            print(f"    {r.pair_id} trial{int(r.trial_number):>2}  "
                  f"max_diff={r.max_video_audio_dur_diff_s:.2f}s  (audio={r.audio_dur_s:.1f}s)")

    n_clean = int(((rep.audio_exists) & (rep.videos_present == 4)
                   & (rep.textgrid_exists) & (rep.gyro_present)).sum())
    print(f"\nTrials with ALL modalities present & keyed to metadata: {n_clean}/{n_meta}")
    print(f"Wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
