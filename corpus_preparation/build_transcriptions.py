"""Populate Corpus/transcriptions/<group>/ from transcriptions/textgrids/.

Source filename schema (9 underscore-separated tokens):
  <g1>_<g2>_<trial>_1_<YYYYMMDD>_<HHMMSS>_<target_word>_<src_cond>_<p1|p2>.TextGrid

Output filename (self-describing; unified pattern shared with Corpus/audio/):
  <g1>_<g2>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target_word>_<clue_giver_condition>_<p1|p2>.TextGrid

The output's <condition> token is the authoritative per-trial value from
metadata (`clue_giver_condition`), not the source filename's `<src_cond>`
token — the latter tracks one specific participant's posture for the block
and disagrees with the per-trial clue-giver on ~20% of rows.

Group filter: only groups that also appear under `exp_data/` are written; any
existing group subfolder under the destination that is not in that allowlist
is removed so re-runs converge to exactly the allowed set.

Idempotent: re-running produces the same output. Files are copied (not moved)
so the read-only `transcriptions/textgrids/` source is untouched.
"""

from pathlib import Path
import shutil
import sys

import pandas as pd

REPO = Path(__file__).resolve().parent
SRC = REPO / "transcriptions" / "textgrids"
DST = REPO / "Corpus" / "transcriptions"
EXP = REPO / "exp_data"
METADATA_CSV = REPO / "metadata" / "BMC_combined_all_trials_corpus.csv"

# Same set as build_metadata.py and build_video_audio.py.
EXCLUDED_GROUPS = {"101_201", "122_222", "119_219"}


def canonical_name(src_name: str, condition: str) -> str:
    """Build the published TextGrid filename.

    The `condition` argument is supplied by the caller (per-trial
    `clue_giver_condition` from metadata) and replaces the source filename's
    `<src_cond>` token. The source token is parsed only for validation.
    """
    stem = src_name[: -len(".TextGrid")]
    parts = stem.split("_")
    if len(parts) != 9:
        raise ValueError(f"unexpected token count in {src_name!r}")
    g1, g2, trial, _one, yyyymmdd, hhmmss, target, src_cond, speaker = parts
    if src_cond not in {"board", "ground"}:
        raise ValueError(f"unexpected source condition {src_cond!r} in {src_name!r}")
    if condition not in {"board", "ground"}:
        raise ValueError(f"unexpected condition {condition!r} for {src_name!r}")
    if speaker not in {"p1", "p2"}:
        raise ValueError(f"unexpected speaker {speaker!r} in {src_name!r}")
    return (
        f"{g1}_{g2}_trial{int(trial):02d}_{yyyymmdd}_{hhmmss}_"
        f"{target}_{condition}_{speaker}.TextGrid"
    )


def allowed_groups() -> set[str]:
    if not EXP.is_dir():
        raise SystemExit(f"exp_data missing: {EXP}")
    return {p.name for p in EXP.iterdir() if p.is_dir() and "_" in p.name} - EXCLUDED_GROUPS


def load_condition_lookup(csv_path: Path) -> dict[tuple[str, int], str]:
    """Return {(group_name, trial_number): clue_giver_condition} from master CSV."""
    if not csv_path.is_file():
        raise SystemExit(f"metadata missing: {csv_path}")
    df = pd.read_csv(csv_path, dtype={"group_name": str})
    return {
        (str(row["group_name"]), int(row["trial_number"])): str(row["clue_giver_condition"])
        for _, row in df.iterrows()
    }


def main() -> int:
    if not SRC.is_dir():
        print(f"source missing: {SRC}", file=sys.stderr)
        return 1
    DST.mkdir(parents=True, exist_ok=True)

    allow = allowed_groups()
    cond_lookup = load_condition_lookup(METADATA_CSV)

    sources = sorted(p for p in SRC.iterdir() if p.suffix == ".TextGrid")
    copied = 0
    skipped = 0
    skipped_filtered = 0
    skipped_no_metadata = 0
    for src in sources:
        parts = src.name.split("_")
        group = "_".join(parts[:2])
        if group not in allow:
            skipped_filtered += 1
            continue
        trial = int(parts[2])
        condition = cond_lookup.get((group, trial))
        if condition is None:
            skipped_no_metadata += 1
            continue
        out_dir = DST / group
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / canonical_name(src.name, condition)
        if out_path.exists() and out_path.stat().st_size == src.stat().st_size:
            skipped += 1
            continue
        shutil.copy2(src, out_path)
        copied += 1

    removed_groups = []
    for sub in sorted(p for p in DST.iterdir() if p.is_dir()):
        if sub.name not in allow:
            shutil.rmtree(sub)
            removed_groups.append(sub.name)

    groups = sorted({p.name for p in DST.iterdir() if p.is_dir()})
    print(f"allowed groups (from exp_data): {len(allow)}")
    print(f"groups in destination: {len(groups)}")
    print(f"copied: {copied}")
    print(f"skipped (already up-to-date): {skipped}")
    print(f"skipped (group not in exp_data): {skipped_filtered}")
    print(f"skipped (no metadata row for this trial): {skipped_no_metadata}")
    print(f"removed group folders: {len(removed_groups)}")
    for g in removed_groups:
        print(f"  - {g}")
    print(f"total TextGrids in destination: {sum(1 for _ in DST.rglob('*.TextGrid'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
