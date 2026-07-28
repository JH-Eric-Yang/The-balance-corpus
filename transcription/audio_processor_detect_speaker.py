"""Assign each transcribed word to a speaker and generate per-trial TextGrids.

Pipeline position: step 2, after WhisperX transcription (`new_transcription.py`
/ `batch_transcription.py`) and before pause annotation
(`audio_processor_add_pause.py`).

Each trial is one stereo WAV with one participant per channel (left =
Speaker 1, right = Speaker 2). For every word in the WhisperX JSON, the RMS
amplitude of each channel over the word's time span decides which speaker
produced it. Speakers are then mapped to the clue-giver / guesser roles from
the counterbalanced trial schedule (see `assign_speaker_roles`), and a Praat
TextGrid is written with three interval tiers: "clue-giver", "guesser", and an
initially empty "noise" tier that annotators fill during manual correction.

Expected layout: `Input/<pair_id>/all_audios/*.wav` with matching
`Transcription/<same_name>.json`; TextGrids are written to
`Input/<pair_id>/all_textgrids/`.
"""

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
        
        # Use word_segments directly if available, otherwise extract from segments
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
    
    # Ensure valid sample indices
    start_sample = max(0, start_sample)
    end_sample = min(len(left_channel), end_sample)
    
    if start_sample >= end_sample:
        return "unknown"
    
    # Extract segments for each channel
    left_segment = left_channel[start_sample:end_sample]
    right_segment = right_channel[start_sample:end_sample]
    
    # Calculate RMS volume for each channel
    left_rms = calculate_rms_volume(left_segment)
    right_rms = calculate_rms_volume(right_segment)
    
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    left_rms += epsilon
    right_rms += epsilon
    
    # Assign to speaker with higher volume
    if left_rms > right_rms:
        return "speaker1"  # Left channel = Speaker 1
    else:
        return "speaker2"  # Right channel = Speaker 2

def parse_trial_number(filename):
    """Extract trial number from filename pattern."""
    # Match patterns like: participant1_participant2_trialNumber_mic_ymd_tms_targetWord_Condition_participantNumber
    # Example: 104_204_23_1_20250114_102817_spinach_board_p2.wav
    match = re.search(r'^\d+_\d+_(\d+)_', filename)
    if match:
        return int(match.group(1))
    return None

def assign_speaker_roles(trial_number):
    """Assign clue-giver and guesser roles based on trial number."""
    if trial_number is None:
        return None, None
    
    # Trials 12-21 and 34-43: Speaker 2 = clue-giver, Speaker 1 = guesser
    # Trials 23-32 and 45-54: Speaker 1 = clue-giver, Speaker 2 = guesser
    if (12 <= trial_number <= 21) or (34 <= trial_number <= 43):
        return "guesser", "clue-giver"  # speaker1_role, speaker2_role
    elif (23 <= trial_number <= 32) or (45 <= trial_number <= 54):
        return "clue-giver", "guesser"  # speaker1_role, speaker2_role
    else:
        print(f"Warning: Trial {trial_number} does not match expected ranges")
        return "unknown", "unknown"

def create_textgrid_content(words, speaker1_role, speaker2_role, audio_duration=None):
    """Create TextGrid file content with three tiers: clue-giver, guesser, and noise."""
    if not words:
        return ""

    # Separate words by speaker role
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

    # Find overall time range, extend to full audio duration if available
    all_times = []
    for word in words:
        if 'start' in word and 'end' in word:
            all_times.extend([word['start'], word['end']])

    if not all_times:
        xmin, xmax = 0.0, audio_duration or 1.0
    else:
        xmin = 0.0  # Always start from beginning
        xmax = audio_duration or max(all_times)  # Extend to full audio duration

    def create_intervals(word_list):
        """Create intervals for a tier with only word intervals."""
        if not word_list:
            return f'        intervals [1]:\n            xmin = {xmin}\n            xmax = {xmax}\n            text = ""\n', 1

        intervals = []
        sorted_words = sorted(word_list, key=lambda x: x.get('start', 0))

        for i, word in enumerate(sorted_words, 1):
            start_time = word.get('start', 0)
            end_time = word.get('end', start_time + 0.1)
            text = word.get('word', '').strip()

            intervals.append(f'        intervals [{i}]:\n            xmin = {start_time}\n            xmax = {end_time}\n            text = "{text}"\n')

        return ''.join(intervals), len(sorted_words)

    # Generate intervals for clue-giver and guesser tiers
    clue_intervals, clue_count = create_intervals(clue_giver_words)
    guess_intervals, guess_count = create_intervals(guesser_words)

    # Create noise tier with single empty interval
    noise_intervals = f'        intervals [1]:\n            xmin = {xmin}\n            xmax = {xmax}\n            text = ""\n'
    noise_count = 1

    # Create complete TextGrid content with three tiers
    textgrid_content = f"""File type = "ooTextFile"
Object class = "TextGrid"

xmin = {xmin}
xmax = {xmax}
tiers? <exists>
size = 3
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
{guess_intervals}    item [3]:
        class = "IntervalTier"
        name = "noise"
        xmin = {xmin}
        xmax = {xmax}
        intervals: size = {noise_count}
{noise_intervals}"""

    return textgrid_content

def process_audio_file(audio_file_path, output_folder):
    """Process a single audio file."""
    audio_file = Path(audio_file_path)
    audio_name = audio_file.stem

    print(f"Processing {audio_name}...")

    # Look for corresponding JSON file in Output folder
    output_dir = Path("Transcription")
    json_file = output_dir / f"{audio_name}.json"

    if not json_file.exists():
        print(f"  No corresponding JSON file found: {json_file}")
        return False

    try:
        # Load audio and transcription
        left_channel, right_channel, sr = load_audio_stereo(audio_file)
        if left_channel is None:
            return False

        # Calculate audio duration
        audio_duration = len(left_channel) / sr

        words = load_whisperx_json(json_file)
        if words is None:
            return False

        # Parse trial number and assign roles
        trial_number = parse_trial_number(audio_name)
        speaker1_role, speaker2_role = assign_speaker_roles(trial_number)

        if speaker1_role is None:
            print(f"  Could not determine speaker roles for {audio_name}")
            return False

        print(f"  Trial {trial_number}: Speaker 1 = {speaker1_role}, Speaker 2 = {speaker2_role}")

        # Assign speakers to each word based on volume
        for word in words:
            if 'start' in word and 'end' in word:
                speaker = assign_speaker_by_volume(
                    left_channel, right_channel, sr,
                    word['start'], word['end']
                )
                word['speaker'] = speaker

        # Generate TextGrid content
        textgrid_content = create_textgrid_content(words, speaker1_role, speaker2_role, audio_duration)

        # Save TextGrid file in all_textgrids folder
        textgrid_path = output_folder / f"{audio_name}.TextGrid"
        with open(textgrid_path, 'w', encoding='utf-8') as f:
            f.write(textgrid_content)

        print(f"  Generated {textgrid_path.name}")
        return True

    except Exception as e:
        print(f"  Error processing {audio_name}: {e}")
        return False

def main():
    """Main function to process all audio files in Input subfolders."""
    input_dir = Path("Input")

    if not input_dir.exists():
        print(f"Input directory '{input_dir}' not found")
        return

    total_processed = 0
    total_success = 0

    # Iterate through session folders (e.g., 101_201, 102_202)
    for session_folder in input_dir.iterdir():
        if not session_folder.is_dir():
            continue

        print(f"\nProcessing session: {session_folder.name}")

        # Look for all_audios folder
        audios_folder = session_folder / "all_audios"
        textgrids_folder = session_folder / "all_textgrids"

        if not audios_folder.exists():
            print(f"  No all_audios folder found in {session_folder.name}")
            continue

        # Ensure all_textgrids folder exists
        textgrids_folder.mkdir(exist_ok=True)

        # Find all .wav files in all_audios folder
        wav_files = list(audios_folder.glob("*.wav"))

        if not wav_files:
            print(f"  No .wav files found in {audios_folder}")
            continue

        print(f"  Found {len(wav_files)} audio files")

        # Sort files by name for consistent processing order
        wav_files.sort(key=lambda x: x.name)

        for wav_file in wav_files:
            total_processed += 1
            if process_audio_file(wav_file, textgrids_folder):
                total_success += 1

    print(f"\n=== Summary ===")
    print(f"Total audio files processed: {total_processed}")
    print(f"Successful: {total_success}")
    print(f"Failed: {total_processed - total_success}")

if __name__ == "__main__":
    main()