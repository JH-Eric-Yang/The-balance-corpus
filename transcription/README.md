# WhisperX verbatim transcription pipeline

The automatic transcription pipeline used for the balance corpus: verbatim speech-to-text with disfluency preservation, word-level forced alignment, stereo-channel speaker assignment, and Praat TextGrid generation with pause annotation. The TextGrids produced here were subsequently verified and corrected manually by trained research assistants; the released corpus contains the corrected versions.

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA support
- [WhisperX](https://github.com/m-bain/whisperX)
- librosa, numpy

## Pipeline steps

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `new_transcription.py` / `batch_transcription.py` | WhisperX transcription (large-v3, verbatim settings) with wav2vec 2.0 word-level alignment; batch mode processes `input_audio/<session>/all_audios/` and keeps the JSON outputs. |
| 2 | `audio_processor_detect_speaker.py` | Assigns each word to a speaker from the stereo channels' RMS energy, maps speakers to clue-giver/guesser roles from the trial schedule, and writes a three-tier TextGrid (clue-giver, guesser, noise). |
| 3 | `audio_processor_add_pause.py` | Merges adjacent word intervals separated by less than 200 ms into speech units and marks gaps of 200 ms or more with `<pause>`; background tiers are preserved without pause insertion. |
| 4 | `audio_processor_add_empty_intervals.py` | Extends every tier to the full audio duration, adding empty boundary intervals so the TextGrids are well-formed for Praat. |

## Usage

```bash
# 1. Transcribe (single file or batch)
python new_transcription.py <input_audio.wav> <output_directory>
python batch_transcription.py

# 2-4. TextGrid generation and post-processing
# Organize files as Input/<pair_id>/all_audios/*.wav with the WhisperX JSON
# in Transcription/, then run in order:
python audio_processor_detect_speaker.py
python audio_processor_add_pause.py
python audio_processor_add_empty_intervals.py
```

## Method

See [description.md](description.md) for a full description of the transcription procedure.
