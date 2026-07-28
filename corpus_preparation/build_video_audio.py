"""Build Corpus/video/ and Corpus/audio/ from exp_data/ (modality-first layout).

See docs/superpowers/specs/2026-04-25-corpus-video-audio-build-design.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
EXP_DATA = REPO_ROOT / "exp_data"

# Group-level exclusions (same set as build_metadata.py and build_transcriptions.py):
# 101_201 — mic-rustling artefacts; 122_222 — participant_exclusion=1;
# 119_219 — ~11-min IMU dropout voiding gyroscope for trials 12-43.
# Excluded pairs are not part of the publishable corpus, so we skip them
# entirely (rather than copying + listing in _excluded_trials.csv).
EXCLUDED_GROUPS = {"101_201", "122_222", "119_219"}
METADATA_CSV = REPO_ROOT / "metadata" / "BMC_combined_all_trials_corpus.csv"
CORPUS = REPO_ROOT / "Corpus"
PROCESS_LOG = REPO_ROOT / "process.md"


def load_metadata(csv_path: Path) -> dict[tuple[str, int], dict]:
    """Return {(group_name, trial_number_int): row_dict} for every metadata row."""
    df = pd.read_csv(csv_path, dtype={"group_name": str})
    df["trial_number"] = df["trial_number"].astype(int)
    out: dict[tuple[str, int], dict] = {}
    for row in df.to_dict(orient="records"):
        out[(row["group_name"], row["trial_number"])] = row
    return out


def parse_trial_dir(group: str, trial_dir: Path) -> dict:
    """Inspect one Trial_<N>/ folder and return what's on disk.

    Returns a dict with keys:
        trial_int (int): trial number parsed from the folder name.
        audio_src (Path | None): the first audio_*.wav in the trial folder, or None.
        videos (list[tuple[role, cam, path]]): present cam files only.
            role is 'clue_giver' or 'guesser' (source folder name).
            cam is 'cam01' or 'cam02'.
            Missing video files are dropped; the caller is expected to warn.

    `group` is accepted for API symmetry with derive_canonical_names / plan_copies;
    it is not used inside this function.
    """
    del group  # acknowledge the unused parameter
    name = trial_dir.name
    if not name.startswith("Trial_"):
        raise ValueError(f"Not a trial dir: {trial_dir}")
    trial_int = int(name.removeprefix("Trial_"))

    audios = sorted(trial_dir.glob("audio_*.wav"))
    audio_src = audios[0] if audios else None

    videos: list[tuple[str, str, Path]] = []
    for role in ("clue_giver", "guesser"):
        for cam in ("cam01", "cam02"):
            p = trial_dir / role / "videos" / f"{cam}.avi"
            if p.is_file():
                videos.append((role, cam, p))
    return {"trial_int": trial_int, "audio_src": audio_src, "videos": videos}


def _extract_datetime_tokens(audio_file_name: str) -> tuple[str, str]:
    """Pull tokens 5 and 6 (YYYYMMDD, HHMMSS) from a metadata audio_file_name.

    Format: <p1id>_<p2id>_<trial>_1_<YYYYMMDD>_<HHMMSS>_<word>_<cond>_<spk>.wav
              1       2     3    4     5         6        7      8     9
    """
    base = audio_file_name.removesuffix(".wav")
    toks = base.split("_")
    if len(toks) != 9:
        raise ValueError(f"audio_file_name has {len(toks)} tokens, expected 9: {audio_file_name!r}")
    return toks[4], toks[5]


_ROLE_TO_FILENAME = {"clue_giver": "clueGiver", "guesser": "guesser"}


def derive_canonical_names(group: str, parsed: dict, meta_row: dict | None) -> list[tuple[Path, Path]]:
    """Return list of (src, dst) pairs for one trial.

    If meta_row is None -> preparation trial: only video files emitted, with
    'preparation_' prefix and no metadata-derived tokens.
    If meta_row is given -> real trial: audio (if present on disk) + four videos
    with full TextGrid-style canonical name.

    Raises:
        ValueError: if meta_row has NaN in a required field or a malformed
            audio_file_name. The caller is expected to catch this and warn.
    """
    trial = parsed["trial_int"]
    pairs: list[tuple[Path, Path]] = []
    audio_dir = CORPUS / "audio" / group
    video_dir = CORPUS / "video" / group

    if meta_row is None:
        # Preparation trial: preparation_<group>_<trial>_<role>_<cam>.avi
        for role, cam, src in parsed["videos"]:
            role_tok = _ROLE_TO_FILENAME[role]
            fname = f"preparation_{group}_{trial}_{role_tok}_{cam}.avi"
            dst = video_dir / role / fname
            pairs.append((src, dst))
        return pairs

    # Real trial
    for field in ("target_word", "clue_giver_condition", "audio_file_name"):
        if pd.isna(meta_row[field]):
            raise ValueError(
                f"required field {field!r} is NaN in metadata row for {group} trial {trial}"
            )
    target_word = str(meta_row["target_word"])
    condition = str(meta_row["clue_giver_condition"])
    audio_file_name = str(meta_row["audio_file_name"])
    yyyymmdd, hhmmss = _extract_datetime_tokens(audio_file_name)
    # Unified canonical pattern (matches Corpus/transcriptions/ and the
    # metadata's audio_file_name/textgrid_file_name columns):
    #   <group>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target>_<condition>[_<spk>|_<role>_<cam>]
    # The condition here is `clue_giver_condition` from metadata — already the
    # authoritative per-trial value, replacing the source filename's p1-tied
    # condition token.
    base = f"{group}_trial{int(trial):02d}_{yyyymmdd}_{hhmmss}_{target_word}_{condition}"

    if parsed["audio_src"] is not None:
        dst_audio = audio_dir / f"{base}.wav"
        pairs.append((parsed["audio_src"], dst_audio))

    for role, cam, src in parsed["videos"]:
        role_tok = _ROLE_TO_FILENAME[role]
        fname = f"{base}_{role_tok}_{cam}.avi"
        dst = video_dir / role / fname
        pairs.append((src, dst))
    return pairs


def plan_copies(metadata: dict[tuple[str, int], dict]) -> dict:
    """Walk EXP_DATA and produce {pairs, excluded, warnings, prep_trials, real_trials}.

    pairs: list of (src, dst, kind) where kind in {'audio', 'video'}.
    excluded: list of dicts for Corpus/_excluded_trials.csv (participant_exclusion==1).
    warnings: list of str messages (non-fatal anomalies).
    prep_trials, real_trials: counts.
    """
    pairs: list[tuple[Path, Path, str]] = []
    excluded: list[dict] = []
    warnings: list[str] = []
    prep_trials = 0
    real_trials = 0

    if not EXP_DATA.is_dir():
        raise SystemExit(f"exp_data not found at {EXP_DATA}")

    for group_dir in sorted(EXP_DATA.iterdir()):
        if not group_dir.is_dir():
            continue
        group = group_dir.name
        if group in EXCLUDED_GROUPS:
            continue
        for trial_dir in sorted(group_dir.iterdir()):
            if not trial_dir.is_dir() or not trial_dir.name.startswith("Trial_"):
                continue
            try:
                parsed = parse_trial_dir(group, trial_dir)
            except ValueError as e:
                warnings.append(f"skip {trial_dir}: {e}")
                continue

            if len(parsed["videos"]) < 4:
                warnings.append(
                    f"{group}/{trial_dir.name}: only {len(parsed['videos'])} of 4 videos present"
                )

            meta_row = metadata.get((group, parsed["trial_int"]))

            try:
                trial_pairs = derive_canonical_names(group, parsed, meta_row)
            except ValueError as e:
                warnings.append(f"{group}/{trial_dir.name}: name derivation failed ({e}); skipped")
                continue

            if meta_row is None:
                prep_trials += 1
            else:
                real_trials += 1
                excl_val = meta_row.get("participant_exclusion", 0)
                if not pd.isna(excl_val) and int(excl_val) == 1:
                    excluded.append({
                        "group_name": group,
                        "trial_number": parsed["trial_int"],
                        "target_word": meta_row.get("target_word", ""),
                        "clue_giver_condition": meta_row.get("clue_giver_condition", ""),
                        "reason": "participant_exclusion=1",
                    })

            for src, dst in trial_pairs:
                kind = "audio" if dst.suffix == ".wav" else "video"
                pairs.append((src, dst, kind))

    return {
        "pairs": pairs,
        "excluded": excluded,
        "warnings": warnings,
        "prep_trials": prep_trials,
        "real_trials": real_trials,
    }


def _print_plan(plan: dict) -> None:
    for src, dst, kind in plan["pairs"]:
        rel_dst = dst.relative_to(REPO_ROOT)
        rel_src = src.relative_to(REPO_ROOT)
        print(f"PLAN {kind:5s} {rel_src} -> {rel_dst}")
    for w in plan["warnings"]:
        print(f"WARN {w}")
    print(
        f"SUMMARY real_trials={plan['real_trials']} prep_trials={plan['prep_trials']} "
        f"pairs={len(plan['pairs'])} excluded_rows={len(plan['excluded'])} "
        f"warnings={len(plan['warnings'])}"
    )


def copy_or_skip(src: Path, dst: Path) -> str:
    """Copy src -> dst, creating parent dirs. Return 'copied' or 'skipped'.

    Skipped iff dst exists and os.path.getsize matches src. Otherwise overwrite.
    Uses shutil.copy2 to preserve mtimes.
    """
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "copied"


def execute_plan(plan: dict) -> dict:
    """Run all copies. Return {copied, skipped} counts."""
    copied = 0
    skipped = 0
    for src, dst, _kind in plan["pairs"]:
        action = copy_or_skip(src, dst)
        if action == "copied":
            copied += 1
        else:
            skipped += 1
    return {"copied": copied, "skipped": skipped}


def write_excluded_report(rows: list[dict], out_path: Path) -> None:
    """Write Corpus/_excluded_trials.csv. Always writes (empty file with header if no rows)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["group_name", "trial_number", "target_word", "clue_giver_condition", "reason"]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["group_name"], x["trial_number"])):
            w.writerow({k: r.get(k, "") for k in fields})


def append_process_log(plan: dict, counts: dict) -> None:
    """Append a single dated entry to process.md describing this build.

    Idempotent on re-run: if an entry with today's heading already exists,
    no second entry is written.
    """
    date_str = datetime.date.today().isoformat()
    heading = f"## {date_str} — Build Corpus/video/ and Corpus/audio/ from exp_data/"
    if PROCESS_LOG.exists() and heading in PROCESS_LOG.read_text():
        return
    entry = f"""
{heading}

- **What was done:** Walked `exp_data/` and copied every `Trial_<N>/` audio (when present) and four-camera video set into `Corpus/audio/<group>/` and `Corpus/video/<group>/{{clue_giver,guesser}}/`, naming files with the TextGrid-style canonical schema. Wrote `Corpus/_excluded_trials.csv`.
- **Why:** Implements the video+audio portion of the cleaned corpus layout in `CLAUDE.md` (modality-first). Spec: `docs/superpowers/specs/2026-04-25-corpus-video-audio-build-design.md`.
- **Inputs:** `exp_data/<group>/Trial_<N>/`, `metadata/BMC_combined_all_trials_corpus.csv` (columns `group_name`, `trial_number`, `audio_file_name`, `target_word`, `clue_giver_condition`, `participant_exclusion`).
- **Outputs:** `Corpus/video/<group>/{{clue_giver,guesser}}/*.avi`, `Corpus/audio/<group>/*.wav`, `Corpus/_excluded_trials.csv`.
- **Script:** `build_video_audio.py`.
- **Notes / caveats:** Permissive emit — `participant_exclusion=1` trials are copied and listed in `_excluded_trials.csv`. Trials with no metadata row are emitted as `preparation_<group>_<trial>_<role>_<cam>.avi` (no audio for these). Trial numbers are not zero-padded. Real run summary: real_trials={plan['real_trials']}, prep_trials={plan['prep_trials']}, copied={counts['copied']}, skipped={counts['skipped']}, excluded_rows={len(plan['excluded'])}, warnings={len(plan['warnings'])}.
"""
    if not PROCESS_LOG.exists():
        PROCESS_LOG.write_text("# Processing log\n")
    with PROCESS_LOG.open("a") as f:
        f.write(entry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the copy plan without writing.")
    args = parser.parse_args(argv)

    metadata = load_metadata(METADATA_CSV)
    plan = plan_copies(metadata)

    if args.dry_run:
        _print_plan(plan)
        return 0

    CORPUS.mkdir(exist_ok=True)
    counts = execute_plan(plan)
    print(
        f"COPY copied={counts['copied']} skipped={counts['skipped']} "
        f"warnings={len(plan['warnings'])}"
    )
    for w in plan["warnings"]:
        print(f"WARN {w}")
    excluded_csv = CORPUS / "_excluded_trials.csv"
    write_excluded_report(plan["excluded"], excluded_csv)
    print(f"REPORT {excluded_csv.relative_to(REPO_ROOT)} rows={len(plan['excluded'])}")
    append_process_log(plan, counts)
    print(f"LOG appended entry to {PROCESS_LOG.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
