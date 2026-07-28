# The-balance-corpus

The balance corpus: An audiovisual dataset of adult–adult interactions while playing a Taboo word-guessing game under postural stability constraints.

This repository contains the code used for data collection and preprocessing of the balance corpus, as described in the accompanying Data Descriptor. The corpus itself (video, audio, transcripts, gyroscope recordings, and metadata for 30 pairs) is archived on Zenodo: https://doi.org/10.5281/zenodo.19853626 (CC BY 4.0). A 10-pair preview can be browsed online at https://thebalancecorpus.warwick.ac.uk/.

## Repository structure

| Folder | Contents |
|--------|----------|
| `experiment/` | The PsychoPy experiment script (`BMC.py`) that presented the Taboo task and orchestrated recording, together with the stimulus lists (target and taboo words). |
| `audio_visual_recorder/` | The custom audio-visual recording classes integrated with PsychoPy: multi-camera video capture, per-participant microphone recording, and a utility that collects the millisecond-precision camera start timestamps used for stream alignment. |
| `transcription/` | The WhisperX-based automatic transcription pipeline: verbatim transcription with word-level forced alignment, stereo-channel speaker assignment, TextGrid generation, and pause annotation. See `transcription/README.md` and `transcription/description.md` for details. |
| `textgrid_tools/` | Utilities for working with the released transcripts, including `textgrid_to_csv.py`, which converts the corpus TextGrid files to plain CSV. |
| `corpus_preparation/` | The scripts that assembled the released corpus from the raw session recordings: metadata, video/audio layout and MP4 encoding, transcription renaming, PsychoPy timestamp recovery, gyroscope trial slicing, and the final cross-modality validation. |

## Typical pipeline

1. **Data collection** — `experiment/BMC.py` runs the Taboo task in PsychoPy and drives the recorder classes in `audio_visual_recorder/` so that each trial produces synchronized multi-camera video and stereo audio with millisecond-precision start timestamps.
2. **Automatic transcription** — the scripts in `transcription/` transcribe each trial's stereo WAV with WhisperX (large-v3, verbatim settings), align words with wav2vec 2.0, assign each word to a speaker from the stereo channels' RMS energy, map speakers to clue-giver/guesser roles from the trial schedule, and export Praat TextGrids with pause annotations. The automatic transcripts were subsequently manually verified and corrected; the released corpus contains the corrected TextGrids.
3. **Working with the released transcripts** — `textgrid_tools/textgrid_to_csv.py` flattens the released TextGrid files into a single CSV (one row per annotated interval) for analysis outside Praat:

   ```bash
   python textgrid_tools/textgrid_to_csv.py path/to/transcriptions/ -o transcripts.csv
   ```

## Requirements

The scripts were written for Python 3.11. The experiment additionally requires PsychoPy (v2024.2.3), OpenCV, PyAudio, and pygame; the transcription pipeline requires WhisperX, PyTorch (CUDA), librosa, and NumPy. `textgrid_tools/textgrid_to_csv.py` uses only the Python standard library.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The corpus data on Zenodo is released separately under CC BY 4.0.

## Citation

If you use this code or the corpus, please cite the Data Descriptor and the Zenodo record (https://doi.org/10.5281/zenodo.19853626).
