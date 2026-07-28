"""Build the slim, publishable trial-level metadata for the BMC corpus.

Source: metadata/BMC_combined_all_trials_corpus.csv (66 groups, 2640 rows, 54
columns). Allowlist: directory names under exp_data/ (33 groups, minus the
three pair-level exclusions in EXCLUDED_GROUPS).

Outputs:
  - Corpus/metadata/metadata_cleaned.csv: 1200 rows x 27 columns. Slim
    snake_case schema (see SLIM_COLUMNS); filename columns rewritten to point
    at the corpus-renamed audio (Corpus/audio/) and TextGrid (Corpus/
    transcriptions/) files; `is_success` and `session_date` derived; rows
    sorted by (pair_id, trial_number).
  - Corpus/metadata/data_dictionary.md: human-readable per-column documentation
    (see DATA_DICTIONARY_MD).

Idempotent: overwrites both outputs on each run; source is never modified.
Pre-write invariants assert 1200 rows, 30 pairs, and required non-null fields.

Tests: test_build_metadata.py (run with `python test_build_metadata.py`).
Spec: docs/superpowers/specs/2026-05-28-metadata-simplification-design.md.

Provenance note: this script produced the initial slim metadata table. The
released metadata.csv reflects this output plus later documented adjustments —
participant-level columns (heights/weights, is_success, response time) moved
out to demographics.csv or dropped, `trial_start_time` replaced by the
recording-derived `trial_end_time`, and the video filename columns rewritten
from .avi to .mp4 when the corpus videos were re-encoded.
"""

from pathlib import Path
import re
import sys

import pandas as pd

REPO = Path(__file__).resolve().parent
SRC = REPO / "metadata" / "BMC_combined_all_trials_corpus.csv"
EXP = REPO / "exp_data"
DST_DIR = REPO / "Corpus" / "metadata"
DST = DST_DIR / "metadata_cleaned.csv"

# Groups dropped from the published metadata because at least one modality is
# unusable: 101_201 and 122_222 are participant_exclusion=1 (and have no
# transcriptions); 119_219 has an ~11 min IMU dropout that voids gyroscope
# coverage for trials 12-43. Other modalities still ship all 33 exp_data groups.
EXCLUDED_GROUPS = {"101_201", "122_222", "119_219"}

# Published slim schema. Order is the column order in the output CSV and the
# order documented in Corpus/metadata/data_dictionary.md.
SLIM_COLUMNS = [
    # Identifiers
    "pair_id",
    "participant_1_id",
    "participant_2_id",
    "trial_number",
    # Roles & condition
    "clue_giver_id",
    "clue_giver_condition",
    # Stimulus
    "target_word",
    "taboo_1", "taboo_2", "taboo_3", "taboo_4", "taboo_5",
    "target_word_ser_rating",
    # Outcome / timing
    "is_success",
    "response_time_sec",
    # Demographics
    "p1_height_cm", "p1_weight_kg",
    "p2_height_cm", "p2_weight_kg",
    # File linkage (corpus-renamed). All five filenames share the same base
    # (audio without the .wav extension); video columns add a role+camera tag.
    "audio_file_name",
    "video_clue_giver_cam01",
    "video_clue_giver_cam02",
    "video_guesser_cam01",
    "video_guesser_cam02",
    "textgrid_file_name",
    # Session / timing
    "session_date",
    "trial_start_time",
]

VIDEO_ROLE_CAM = [
    ("video_clue_giver_cam01", "clueGiver", "cam01"),
    ("video_clue_giver_cam02", "clueGiver", "cam02"),
    ("video_guesser_cam01", "guesser", "cam01"),
    ("video_guesser_cam02", "guesser", "cam02"),
]


def _format_trial_start_time(yyyymmdd: str, hhmmss: str) -> str:
    """Format the (YYYYMMDD, HHMMSS) tokens as an ISO datetime string.

    Example: ("20250113", "152455") -> "2025-01-13 15:24:55"
    """
    if len(yyyymmdd) != 8 or len(hhmmss) != 6:
        raise ValueError(f"unexpected token lengths: {yyyymmdd!r}, {hhmmss!r}")
    return (
        f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]} "
        f"{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:6]}"
    )


def _parse_source_tokens(src: str, suffix: str) -> tuple[str, str, int, str, str, str, str]:
    """Parse a 9-token source filename and return (g1, g2, trial, yyyymmdd,
    hhmmss, target, speaker). The source condition token is intentionally
    discarded — see `_audio_corpus_name` / `_textgrid_corpus_name` docstrings.
    """
    parts = src.removesuffix(suffix).split("_")
    if len(parts) != 9:
        raise ValueError(f"unexpected token count in {src!r}")
    g1, g2, trial, _one, yyyymmdd, hhmmss, target, _src_cond, speaker = parts
    return g1, g2, int(trial), yyyymmdd, hhmmss, target, speaker


def _audio_corpus_name(src: str, condition: str) -> str:
    """Map a source audio filename to its Corpus/audio/<pair>/ filename.

    Source form: <g1>_<g2>_<trial>_1_<YYYYMMDD>_<HHMMSS>_<target>_<src_cond>_<spk>.wav
    Corpus form: <g1>_<g2>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target>_<cond>.wav

    NB: the source's `<src_cond>` token tracks one specific participant's
    posture for the block, not the per-trial clue-giver. The `condition`
    argument (caller-supplied per row) is the authoritative per-trial value
    (`clue_giver_condition`) and replaces the source token. The speaker
    suffix is dropped (single audio stream per trial in Corpus/audio/).
    """
    g1, g2, trial, yyyymmdd, hhmmss, target, _spk = _parse_source_tokens(src, ".wav")
    return f"{g1}_{g2}_trial{trial:02d}_{yyyymmdd}_{hhmmss}_{target}_{condition}.wav"


def _textgrid_corpus_name(src: str, condition: str) -> str:
    """Map a source TextGrid filename to its Corpus/transcriptions/<pair>/ filename.

    Source form: <g1>_<g2>_<trial>_1_<YYYYMMDD>_<HHMMSS>_<target>_<src_cond>_<spk>.TextGrid
    Corpus form: <g1>_<g2>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target>_<cond>_<spk>.TextGrid

    Same condition-correction as `_audio_corpus_name`. Speaker suffix is
    preserved (one TextGrid per speaker per trial in Corpus/transcriptions/).
    """
    g1, g2, trial, yyyymmdd, hhmmss, target, speaker = _parse_source_tokens(src, ".TextGrid")
    return f"{g1}_{g2}_trial{trial:02d}_{yyyymmdd}_{hhmmss}_{target}_{condition}_{speaker}.TextGrid"


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the slim-schema transform to a filtered master-metadata DataFrame.

    Input is expected to have the master CSV's column names (group_name,
    clue_giver_pid, target_word_SER, etc.). Output has exactly SLIM_COLUMNS in
    that order. Does not mutate the input.

    Steps:
      1. Rename columns to the published snake_case names.
      2. Derive is_success = response_time_sec is present AND <= 60s
         (trial completed within the 60-second time limit; NaN response means
         no completion was recorded, so the trial counts as a failure).
      3. Derive session_date = first token of `date` split on '_'.
      4. Rewrite audio_file_name and textgrid_file_name to corpus-renamed form.
      5. Select SLIM_COLUMNS in order.
    """
    out = df.rename(columns={
        "group_name": "pair_id",
        "participant_1": "participant_1_id",
        "participant_2": "participant_2_id",
        "clue_giver_pid": "clue_giver_id",
        "target_word_SER": "target_word_ser_rating",
        "response_time": "response_time_sec",
        "p1_height": "p1_height_cm",
        "p1_weight": "p1_weight_kg",
        "p2_height": "p2_height_cm",
        "p2_weight": "p2_weight_kg",
    }).copy()

    out["is_success"] = out["response_time_sec"].notna() & (out["response_time_sec"] <= 60)
    out["session_date"] = out["date"].astype(str).str.split("_", n=1).str[0]
    # trial_start_time: derive from the source audio filename's date+time tokens
    # BEFORE that column is overwritten with the corpus name below.
    trial_starts: list[str] = []
    for src in out["audio_file_name"].astype(str):
        _g1, _g2, _t, yyyymmdd, hhmmss, _tgt, _spk = _parse_source_tokens(src, ".wav")
        trial_starts.append(_format_trial_start_time(yyyymmdd, hhmmss))
    out["trial_start_time"] = trial_starts
    out["audio_file_name"] = [
        _audio_corpus_name(src, cond) for src, cond in zip(
            out["audio_file_name"].astype(str), out["clue_giver_condition"].astype(str)
        )
    ]
    out["textgrid_file_name"] = [
        _textgrid_corpus_name(src, cond) for src, cond in zip(
            out["textgrid_file_name"].astype(str), out["clue_giver_condition"].astype(str)
        )
    ]
    # Video filenames: same base as audio, plus _<role>_<cam>.avi.
    audio_base = out["audio_file_name"].str.removesuffix(".wav")
    for col, role, cam in VIDEO_ROLE_CAM:
        out[col] = audio_base + f"_{role}_{cam}.avi"

    return out[SLIM_COLUMNS].reset_index(drop=True)


def allowed_groups() -> set[str]:
    if not EXP.is_dir():
        raise SystemExit(f"exp_data missing: {EXP}")
    groups = {p.name for p in EXP.iterdir() if p.is_dir() and "_" in p.name}
    return groups - EXCLUDED_GROUPS


REQUIRED_NONNULL = (
    "pair_id", "participant_1_id", "participant_2_id", "trial_number",
    "clue_giver_id", "clue_giver_condition", "target_word",
    "is_success",
    "audio_file_name", "textgrid_file_name", "session_date",
)

DICTIONARY_PATH = DST_DIR / "data_dictionary.md"

DATA_DICTIONARY_MD = """# BMC corpus — trial-level metadata: data dictionary

This dictionary describes every column in `metadata_cleaned.csv` (this folder).

- **Granularity:** one row per trial.
- **Shape:** 1,200 rows × 27 columns (30 participant pairs × 40 trials each).
- **Source:** `metadata/BMC_combined_all_trials_corpus.csv` (master) → row-filtered to corpus groups (`exp_data/` minus `{101_201, 122_222, 119_219}`) → slim-schema transform.
- **Built by:** `build_metadata.py` (idempotent; re-running overwrites this file and the CSV).
- **Spec:** `docs/superpowers/specs/2026-05-28-metadata-simplification-design.md`.

Columns are listed in the same order they appear in the CSV.

## Identifiers

### `pair_id`
- **Type:** str
- **Allowed values:** `<p1>_<p2>` where p1 and p2 are 3-digit participant ids.
- **Description:** The participant pair (a session is one pair playing together).
- **Derivation:** Source `group_name`.
- **Example:** `103_203`.

### `participant_1_id`
- **Type:** int
- **Description:** Numeric id of participant 1 of the pair.
- **Derivation:** Source `participant_1`.
- **Example:** `103`.

### `participant_2_id`
- **Type:** int
- **Description:** Numeric id of participant 2 of the pair.
- **Derivation:** Source `participant_2`.
- **Example:** `203`.

### `trial_number`
- **Type:** int
- **Allowed values:** 12–32 (block 1) or 34–54 (block 2), with trials 22 and 44 absent (intra-block gaps) and 33 absent (inter-block gap); exactly 40 distinct values per pair.
- **Description:** Trial index inherited from the PsychoPy session log after warm-up exclusion. The absent trials reflect items not part of the experimental data (the inter-block boundary plus one omitted item per block). Block and gap positions are deterministic across pairs.
- **Derivation:** Source `trial_number`.
- **Example:** `12`.

## Roles & condition

### `clue_giver_id`
- **Type:** int
- **Description:** Numeric id of whichever participant was the clue-giver on this trial. Equals `participant_1_id` or `participant_2_id`.
- **Derivation:** Source `clue_giver_pid`.
- **Example:** `103`.

### `clue_giver_condition`
- **Type:** str
- **Allowed values:** `board` | `ground`.
- **Description:** Whether the clue-giver was standing on the wobbleboard (`board`) or on the ground (`ground`) for this trial. This is the focal experimental manipulation; the corresponding guesser condition is not in this file (recoverable from the source CSV's block-ordering columns if needed).
- **Derivation:** Source `clue_giver_condition`.
- **Example:** `board`.

## Stimulus

### `target_word`
- **Type:** str
- **Description:** The word the clue-giver had to convey without using any of the five taboo words.
- **Derivation:** Source `target_word`.
- **Example:** `doughnut`.

### `taboo_1` … `taboo_5`
- **Type:** str (five columns)
- **Description:** The five words the clue-giver was forbidden from saying on this trial.
- **Derivation:** Source `taboo_1` … `taboo_5`.
- **Example:** `ring, sweet, fried, hole, glaze`.

### `target_word_ser_rating`
- **Type:** float
- **Units / range:** Sensory Experience Rating from an external norming study; observed range 5.09–6.50 in this corpus. Higher = more sensorially evocative.
- **Description:** Per-word stimulus property (not a participant response).
- **Derivation:** Source `target_word_SER`.
- **Example:** `5.18`.

## Outcome / timing

### `is_success`
- **Type:** bool
- **Description:** `True` if the trial completed within the 60-second time limit (i.e., the guesser identified the word and the clue-giver registered it before timeout); `False` if `response_time_sec` exceeds 60 seconds or is NaN. In this corpus 1070 of 1200 rows are `True` and 130 are `False`.
- **Derivation:** `response_time_sec.notna() AND response_time_sec <= 60`.
- **Example:** `True`.

### `response_time_sec`
- **Type:** float (may be NaN on a subset of overtime trials).
- **Units:** seconds.
- **Description:** Elapsed time from trial start to the clue-giver's first space-bar press (PsychoPy `key_resp_2.rt`). On successful trials (`is_success == True`) this is the moment the clue-giver registered that the guesser got it, and the value is always present. On overtime trials it is either the late/final keypress time (typically ~60–70 s, near the trial time limit) or NaN when no keypress was recorded; in this corpus 110 of 130 overtime rows have a numeric value and 20 are NaN.
- **Derivation:** Source `response_time`.
- **Example:** `17.39`.

## Demographics

### `p1_height_cm`
- **Type:** int
- **Units:** centimeters (inferred from observed range 151–187).
- **Description:** Self-reported height of participant 1 of the pair, repeated on every row of that pair's trials.
- **Derivation:** Source `p1_height`.
- **Example:** `173`.

### `p1_weight_kg`
- **Type:** int
- **Units:** kilograms (inferred from observed range 47–89).
- **Description:** Self-reported weight of participant 1.
- **Derivation:** Source `p1_weight`.
- **Example:** `55`.

### `p2_height_cm`
- **Type:** int
- **Units:** centimeters (inferred from observed range 148–201).
- **Description:** Self-reported height of participant 2.
- **Derivation:** Source `p2_height`.
- **Example:** `182`.

### `p2_weight_kg`
- **Type:** int
- **Units:** kilograms (inferred from observed range 45–98).
- **Description:** Self-reported weight of participant 2.
- **Derivation:** Source `p2_weight`.
- **Example:** `98`.

## File linkage

### `audio_file_name`
- **Type:** str
- **Description:** Filename of the published audio for this trial in `Corpus/audio/<pair_id>/`. Unified canonical pattern: `<g1>_<g2>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target>_<condition>.wav` (NN zero-padded). The `<condition>` token is the per-trial `clue_giver_condition` from this row, not the source filename's labeling. The four `video_*` columns and the `textgrid_file_name` column all share this audio filename's base (the part before `.wav`).
- **Derivation:** Token-rebuilt from source `audio_file_name`, replacing the source's `<condition>` token with the row's `clue_giver_condition` and dropping the trailing `_p[12]` speaker token. Matches `build_video_audio.derive_canonical_names`.
- **Example:** `103_203_trial12_20250113_152455_doughnut_board.wav`.

### `video_clue_giver_cam01`, `video_clue_giver_cam02`, `video_guesser_cam01`, `video_guesser_cam02`
- **Type:** str (four columns)
- **Description:** Filenames of the four videos for this trial. Pattern: `<audio_base>_<role>_<camNN>.avi` where `<audio_base>` is `audio_file_name` minus the `.wav` extension, `<role>` is `clueGiver` or `guesser` (camelCase to match the on-disk filename), and `<camNN>` is `cam01` or `cam02`. Files live under `Corpus/video/<pair_id>/{clue_giver,guesser}/` (note: the on-disk *folder* uses snake_case `clue_giver`, but the *filename* uses camelCase `clueGiver` — a pre-existing convention from `build_video_audio.py`).
- **Derivation:** `<audio_file_name without .wav>_<role>_<cam>.avi`. Purely string-derived from `audio_file_name`; no filesystem lookup.
- **Examples:**
  - `video_clue_giver_cam01`: `103_203_trial12_20250113_152455_doughnut_board_clueGiver_cam01.avi`
  - `video_guesser_cam02`: `103_203_trial12_20250113_152455_doughnut_board_guesser_cam02.avi`
- **Note:** A small number of trials are missing one or more videos on disk (see "Known limitations" below); the column always carries the canonical name even when the file is absent.

### `textgrid_file_name`
- **Type:** str
- **Description:** Filename of the published Praat TextGrid for this trial in `Corpus/transcriptions/<pair_id>/`. Unified canonical pattern: `<g1>_<g2>_trial<NN>_<YYYYMMDD>_<HHMMSS>_<target>_<condition>_<p1|p2>.TextGrid`. Same as `audio_file_name` plus a trailing `_<p1|p2>` speaker tag because each trial has one TextGrid per speaker. The `<condition>` token is the per-trial `clue_giver_condition`.
- **Derivation:** Token-rebuilt from source `textgrid_file_name`, replacing the source's `<condition>` token with the row's `clue_giver_condition`. Matches `build_transcriptions.canonical_name`.
- **Example:** `103_203_trial12_20250113_152455_doughnut_board_p1.TextGrid`.

## Session / timing

### `session_date`
- **Type:** str (ISO `YYYY-MM-DD`)
- **Description:** Calendar date of the recording session (same across all 40 trials of a pair).
- **Derivation:** First underscore-delimited token of source `date` (which has the form `YYYY-MM-DD_HHhMM.SS.mmm`).
- **Example:** `2025-01-13`.

### `trial_start_time`
- **Type:** str (ISO `YYYY-MM-DD HH:MM:SS`, 1-second resolution)
- **Description:** Per-trial wall-clock time at which this trial's audio/video recording began. Varies per trial within a session. Same value is embedded in every modality filename for this trial (`audio_file_name`, the four `video_*` columns, and `textgrid_file_name`), so the column is a convenience for time-based queries — no parsing required.
- **Derivation:** Parsed from the source `audio_file_name`'s tokens 5 and 6 (`YYYYMMDD_HHMMSS`) and reformatted to ISO.
- **Example:** `2025-01-13 15:24:55`.

## Known limitations

- **No exclusion columns.** `participant_exclusion` is `0` for all rows in the source data; trial-level exclusion is not encoded anywhere. The three pairs `{101_201, 122_222, 119_219}` are already row-filtered upstream (by `build_metadata.py`'s allowlist) and do not appear in this file. If finer-grained exclusion arrives later it should be merged in as `trial_exclusion` (bool) and `exclusion_reason` (str).
- **No `guesser_condition`.** Recoverable from the source's `p1_board_condition` / `p2_board_condition` block-ordering columns if needed for analysis.
- **Source filename condition token is unreliable.** The source's `<condition>` token tracks one specific participant's posture for the block, not the per-trial clue-giver. On ~20% of source rows (240 / 1200) this disagreed with `clue_giver_condition`. The published filenames in this corpus correct the discrepancy — the `<condition>` substring in `audio_file_name` / `textgrid_file_name` matches `clue_giver_condition` on every row. Analyses keyed on filename parsing are therefore safe here, but should not be replicated against the raw `transcriptions/textgrids/` or the master CSV's `audio_file_name` / `textgrid_file_name` columns.
- **Video coverage.** Each row's four `video_*` columns are derived purely from the audio filename's base (no filesystem lookup). In this build all 4,800 derived video filenames (1,200 rows × 4 cameras) resolve to existing files under `Corpus/video/<pair_id>/{clue_giver,guesser}/`. If you re-run the pipeline against a different `exp_data/` snapshot, check `os.path.exists` per cell — `build_video_audio.py` prints WARN lines for any trial with fewer than 4 of 4 videos.
"""


def main() -> int:
    if not SRC.is_file():
        print(f"source missing: {SRC}", file=sys.stderr)
        return 1
    DST_DIR.mkdir(parents=True, exist_ok=True)

    allow = allowed_groups()
    df = pd.read_csv(SRC)
    src_groups = set(df["group_name"].unique())

    filtered = df[df["group_name"].isin(allow)].copy()
    out = transform(filtered)
    out = out.sort_values(["pair_id", "trial_number"]).reset_index(drop=True)

    # --- Invariants: fail loud rather than silently publish drift. ---
    assert len(out) == 1200, f"expected 1200 rows, got {len(out)}"
    assert out["pair_id"].nunique() == 30, (
        f"expected 30 pairs, got {out['pair_id'].nunique()}"
    )
    assert list(out.columns) == SLIM_COLUMNS, "column set drift"
    for col in REQUIRED_NONNULL:
        n_null = out[col].isna().sum()
        assert n_null == 0, f"{col} has {n_null} null value(s)"
    bad_cond = set(out["clue_giver_condition"].unique()) - {"board", "ground"}
    assert not bad_cond, f"unexpected clue_giver_condition values: {bad_cond}"

    out.to_csv(DST, index=False)
    DICTIONARY_PATH.write_text(DATA_DICTIONARY_MD, encoding="utf-8")

    out_groups = set(out["pair_id"].unique())
    missing_from_metadata = sorted(allow - src_groups)
    dropped_groups = sorted(src_groups - allow)

    print(f"source rows: {len(df)} ({len(src_groups)} groups)")
    print(f"allowed groups (from exp_data): {len(allow)}")
    print(f"output rows: {len(out)} ({len(out_groups)} groups, {len(out.columns)} columns)")
    print(f"output: {DST.relative_to(REPO)}")
    print(f"dictionary: {DICTIONARY_PATH.relative_to(REPO)}")
    if missing_from_metadata:
        print(f"WARN allowed groups not present in source metadata: {missing_from_metadata}")
    print(f"dropped groups (in metadata but not in exp_data): {len(dropped_groups)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
