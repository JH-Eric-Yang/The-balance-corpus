# WhisperX Verbatim Transcription Pipeline

A speech transcription pipeline for generating verbatim transcripts with disfluency preservation, stereo-channel speaker diarization, and Praat TextGrid annotation — designed for conversational analysis in behavioral research.

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA support
- [WhisperX](https://github.com/m-bain/whisperX)
- librosa, numpy

## Scripts

| Script | Purpose |
|--------|---------|
| `new_transcription.py` | Core WhisperX transcription with verbatim settings |
| `batch_transcription.py` | Batch processing of multiple audio files |
| `audio_processor_detect_speaker.py` | Stereo-channel speaker detection and TextGrid generation |
| `audio_processor_add_pause.py` | Post-processing to merge intervals and insert pause markers |

## Usage

### Single file transcription

```bash
python new_transcription.py <input_audio.wav> <output_directory>
```

### Batch transcription

Place audio files in `input_audio/<session>/all_audios/` and run:

```bash
python batch_transcription.py
```

### Speaker detection and TextGrid generation

Organize transcribed files in `Input/<session>/Trial_<N>/` with `.wav` and `.json` files, then run:

```bash
python audio_processor_detect_speaker.py
```

### Add pause markers to TextGrid

```bash
python audio_processor_add_pause.py
```

## Method

See [description.md](description.md) for a full description of the transcription procedure in APA format.
