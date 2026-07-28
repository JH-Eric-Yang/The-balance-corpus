# Experiment

`BMC.py` is the PsychoPy (v2024.2.3) experiment script used for data collection. It presents the Taboo word-guessing task — four rounds of 10 trials in which paired participants alternate between clue-giver and guesser roles under board/ground postural conditions — and drives the audio-visual recording classes in `../audio_visual_recorder/`.

At the start of each session the script initializes all connected cameras once, then starts and stops writing the active audio-visual streams per trial: recording begins at trial onset and ends when the experimenter presses a button after a correct guess, or automatically 70 s after onset (the 60-s trial plus a 10-s buffer). For every trial it stores a millisecond-precision timestamp of each camera's recording start in the PsychoPy data files; these timestamps are used in post-processing to align the audio, video, and gyroscope streams.

Stimulus files:

- `Stimuli.xlsx` — target words and their five taboo words for the experimental trials
- `Practice_Stimuli.xlsx` — stimuli for the practice trials
- `Demo_Stimuli.xlsx` — stimuli used in the task demonstration

The script was generated with the PsychoPy Experiment Builder and extended with custom code components. It imports the recording classes as `from tools.multi_cameras_recorder import CameraRecorder` (likewise `tools.microphone_class` and `tools.words_displayer`), so to run it, place the three modules from `../audio_visual_recorder/` in a `tools/` folder next to `BMC.py` (or adjust the imports), together with the stimulus `.xlsx` files.
