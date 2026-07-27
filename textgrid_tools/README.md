# TextGrid tools

Utilities for working with the released transcription files.

## `textgrid_to_csv.py`

Converts Praat TextGrid files to plain CSV — one row per annotated interval with columns `file, tier, interval_index, xmin, xmax, text`. It handles both Praat text formats (the corpus TextGrids use the short format), needs no third-party packages, and skips point tiers.

```bash
# one file -> file.csv next to it
python textgrid_to_csv.py 103_203_12_20250113_152425_music_board_p1.TextGrid

# a whole transcriptions folder -> one combined CSV
python textgrid_to_csv.py path/to/transcriptions/ -o transcripts.csv

# include empty (silence) intervals
python textgrid_to_csv.py file.TextGrid --keep-empty
```

By default, intervals with empty text are omitted; `<pause>` intervals and the `noise` tier are kept as they appear in the TextGrids.
