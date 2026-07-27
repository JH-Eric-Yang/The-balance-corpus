# Audio-visual recorder

Custom recording classes integrated with the PsychoPy experiment (`../experiment/BMC.py`).

| Script | Purpose |
|--------|---------|
| `multi_cameras_recorder.py` | Opens all connected cameras once at session start and writes each camera's stream to a per-trial `.avi` file on demand, embedding a millisecond-precision start timestamp in every filename. |
| `microphone_class.py` | Records each participant's lapel microphone to per-trial WAV files via PyAudio, with the two speakers on separate stereo channels. |
| `words_displayer.py` | Pygame window that shows the current target word and taboo words to the experimenter/participants. |
| `build_recording_times_csv.py` | Scans the recorded `.avi` files and builds a CSV of each camera's recording-start time per trial, used to align the audio, video, and gyroscope streams. |
