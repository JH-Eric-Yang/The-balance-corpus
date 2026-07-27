import os
import json
import numpy as np
import librosa
import re
from pathlib import Path


def load_audio_stereo(audio_path):
    """Load stereo audio file and return left/right channels separately."""
    try:
        audio, sr = librosa.load(audio_path, mono=False, sr=None)

        if audio.shape[0] != 2:
            raise ValueError(f"Expected stereo audio (2 channels), got {audio.shape[0]} channels")

        left_channel = audio[0]   # Speaker 1
        right_channel = audio[1]  # Speaker 2

        return left_channel, right_channel, sr
    except Exception as e:
        print(f"Error loading audio file {audio_path}: {e}")
        return None, None, None


def load_whisperx_json(json_path):
    """Load WhisperX transcription JSON file."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if 'word_segments' in data:
            words = data['word_segments']
        elif 'segments' in data:
            words = []
            for segment in data['segments']:
                if 'words' in segment:
                    words.extend(segment['words'])
        else:
            words = []

        return words
    except Exception as e:
        print(f"Error loading JSON file {json_path}: {e}")
        return None


def calculate_rms_volume(audio_segment):
    """Calculate RMS (root mean square) volume for an audio segment."""
    if len(audio_segment) == 0:
        return 0.0
    return np.sqrt(np.mean(audio_segment**2))


def assign_speaker_by_volume(left_channel, right_channel, sr, start_time, end_time):
    """Assign speaker based on RMS volume comparison between channels."""
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)

    start_sample = max(0, start_sample)
    end_sample = min(len(left_channel), end_sample)

    if start_sample >= end_sample:
        return "unknown"

    left_segment = left_channel[start_sample:end_sample]
    right_segment = right_channel[start_sample:end_sample]

    left_rms = calculate_rms_volume(left_segment)
    right_rms = calculate_rms_volume(right_segment)

    epsilon = 1e-10
    left_rms += epsilon
    right_rms += epsilon

    if left_rms > right_rms:
        return "speaker1"  # Left channel = Speaker 1
    else:
        return "speaker2"  # Right channel = Speaker 2


def parse_trial_number(trial_folder_name):
    """Extract trial number from folder name like 'Trial_12'."""
    match = re.search(r'Trial_(\d+)', trial_folder_name)
    if match:
        return int(match.group(1))
    return None


def assign_speaker_roles(trial_number):
    """Assign clue-giver and guesser roles based on trial number.

    Trials 12-21 and 34-43: Speaker 2 = clue-giver, Speaker 1 = guesser
    Trials 23-32 and 45-54: Speaker 1 = clue-giver, Speaker 2 = guesser
    """
    if trial_number is None:
        return None, None

    if (12 <= trial_number <= 21) or (34 <= trial_number <= 43):
        return "guesser", "clue-giver"  # speaker1_role, speaker2_role
    elif (23 <= trial_number <= 32) or (45 <= trial_number <= 54):
        return "clue-giver", "guesser"  # speaker1_role, speaker2_role
    else:
        print(f"Warning: Trial {trial_number} does not match expected ranges")
        return "unknown", "unknown"


def create_textgrid_content(words, speaker1_role, speaker2_role):
    """Create TextGrid file content with two tiers for clue-giver and guesser."""
    if not words:
        return ""

    clue_giver_words = []
    guesser_words = []

    for word in words:
        speaker = word.get('speaker', 'unknown')
        if speaker == 'speaker1':
            if speaker1_role == 'clue-giver':
                clue_giver_words.append(word)
            else:
                guesser_words.append(word)
        elif speaker == 'speaker2':
            if speaker2_role == 'clue-giver':
                clue_giver_words.append(word)
            else:
                guesser_words.append(word)

    all_times = []
    for word in words:
        if 'start' in word and 'end' in word:
            all_times.extend([word['start'], word['end']])

    if not all_times:
        xmin, xmax = 0.0, 1.0
    else:
        xmin, xmax = min(all_times), max(all_times)

    def create_intervals(word_list):
        if not word_list:
            return f'        intervals [1]:\n            xmin = {xmin}\n            xmax = {xmax}\n            text = ""\n', 1

        intervals = []
        sorted_words = sorted(word_list, key=lambda x: x.get('start', 0))

        for i, word in enumerate(sorted_words, 1):
            start_time = word.get('start', 0)
            end_time = word.get('end', start_time + 0.1)
            text = word.get('word', '').strip()

            intervals.append(
                f'        intervals [{i}]:\n'
                f'            xmin = {start_time}\n'
                f'            xmax = {end_time}\n'
                f'            text = "{text}"\n'
            )

        return ''.join(intervals), len(sorted_words)

    clue_intervals, clue_count = create_intervals(clue_giver_words)
    guess_intervals, guess_count = create_intervals(guesser_words)

    textgrid_content = f"""File type = "ooTextFile"
Object class = "TextGrid"

xmin = {xmin}
xmax = {xmax}
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "clue-giver"
        xmin = {xmin}
        xmax = {xmax}
        intervals: size = {clue_count}
{clue_intervals}    item [2]:
        class = "IntervalTier"
        name = "guesser"
        xmin = {xmin}
        xmax = {xmax}
        intervals: size = {guess_count}
{guess_intervals}"""

    return textgrid_content


def process_trial_folder(trial_folder_path):
    """Process a single trial folder."""
    trial_folder = Path(trial_folder_path)
    trial_name = trial_folder.name

    print(f"Processing {trial_name}...")

    wav_files = list(trial_folder.glob("*.wav"))
    json_files = list(trial_folder.glob("*.json"))

    if not wav_files:
        print(f"  No .wav file found in {trial_name}")
        return False

    if not json_files:
        print(f"  No .json file found in {trial_name}")
        return False

    audio_file = wav_files[0]
    json_file = json_files[0]

    try:
        left_channel, right_channel, sr = load_audio_stereo(audio_file)
        if left_channel is None:
            return False

        words = load_whisperx_json(json_file)
        if words is None:
            return False

        trial_number = parse_trial_number(trial_name)
        speaker1_role, speaker2_role = assign_speaker_roles(trial_number)

        if speaker1_role is None:
            print(f"  Could not determine speaker roles for {trial_name}")
            return False

        print(f"  Trial {trial_number}: Speaker 1 = {speaker1_role}, Speaker 2 = {speaker2_role}")

        for word in words:
            if 'start' in word and 'end' in word:
                speaker = assign_speaker_by_volume(
                    left_channel, right_channel, sr,
                    word['start'], word['end']
                )
                word['speaker'] = speaker

        textgrid_content = create_textgrid_content(words, speaker1_role, speaker2_role)

        textgrid_path = trial_folder / f"{audio_file.stem}.TextGrid"
        with open(textgrid_path, 'w', encoding='utf-8') as f:
            f.write(textgrid_content)

        print(f"  Generated {textgrid_path.name}")
        return True

    except Exception as e:
        print(f"  Error processing {trial_name}: {e}")
        return False


def main():
    """Main function to process all trial folders."""
    input_dir = Path("Input")

    if not input_dir.exists():
        print(f"Input directory '{input_dir}' not found")
        return

    total_processed = 0
    total_success = 0

    for session_folder in input_dir.iterdir():
        if not session_folder.is_dir():
            continue

        print(f"\nProcessing session: {session_folder.name}")

        trial_folders = [f for f in session_folder.iterdir()
                         if f.is_dir() and f.name.startswith("Trial_")]

        if not trial_folders:
            print(f"  No Trial_* folders found in {session_folder.name}")
            continue

        trial_folders.sort(key=lambda x: parse_trial_number(x.name) or 0)

        for trial_folder in trial_folders:
            total_processed += 1
            if process_trial_folder(trial_folder):
                total_success += 1

    print(f"\n=== Summary ===")
    print(f"Total trials processed: {total_processed}")
    print(f"Successful: {total_success}")
    print(f"Failed: {total_processed - total_success}")


if __name__ == "__main__":
    main()
