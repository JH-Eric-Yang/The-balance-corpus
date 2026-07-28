# Corpus preparation

The scripts that built the released corpus files (the Zenodo record) from the raw session recordings. They are published for transparency and reproducibility of the release pipeline; they read the project's internal working directories (raw per-session recordings, the master trial spreadsheet, and an external drive holding the original data), so they are not turnkey tools — paths at the top of each script document what they expect.

| Script | Builds |
|--------|--------|
| `build_metadata.py` | `metadata.csv` — the slim trial-level metadata table, derived from the master trial spreadsheet with participant/trial exclusions applied. |
| `build_video_audio.py` | `videos/` and `audios/` — copies the per-trial recordings into the released modality-first layout with self-describing filenames (pair, trial, timestamp, target word, condition, role) derived from the metadata. |
| `convert_to_mp4.py` | Re-encodes the released videos from MPEG-4 Part 2 AVI to H.264 MP4 (visually lossless CRF 18, timing preserved) so they play in browsers. |
| `build_transcriptions.py` | `transcriptions/` — copies the manually corrected TextGrids into the released layout, renaming them to the unified filename schema with the authoritative per-trial condition from metadata. |
| `psydat_reader.py` | Dependency-free reader that restores PsychoPy `.psydat` experiment files without a PsychoPy installation. |
| `build_trial_timestamps.py` | Millisecond-precision per-trial start/end timestamps recovered from the PsychoPy `.psydat` files via `psydat_reader.py`. |
| `build_recording_start_corpus.py` | Filters the per-camera millisecond recording-start times down to the 1,200 released trials. |
| `build_gyroscope_camerastart.py` | `gyroscope.csv` — slices each trial's segment from the continuous wobble-board IMU session log, windowed from the clue-giver cam01 recording-start time to that time plus the trial's audio duration (the alignment described in the Data Descriptor). |
| `validate_corpus_alignment.py` | Final cross-modality check: verifies that audio, video, gyroscope, and transcriptions are mutually consistent and agree with `metadata.csv` (presence, filename fields, durations, gyroscope windows). |
