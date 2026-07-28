#!/usr/bin/env python3
"""Extend TextGrids to cover the full duration of their audio files.

Pipeline position: step 4 (final automatic step), run after
`audio_processor_add_pause.py` and before manual verification in Praat.

Praat expects a tier's intervals to tile its whole time range. This script
sets every tier's range to [0, audio duration] (duration read from the
matching WAV) and inserts empty intervals before the first and after the last
annotated interval where needed; interior gaps have already been filled with
`<pause>` intervals by the previous step.

Expected layout: `Input/<pair_id>/all_audios/*.wav` +
`Input/<pair_id>/all_textgrids/*.TextGrid`; writes the extended copies (and a
copy of the audio) to the same structure under `Output/`.
"""

import os
import re
import shutil
import wave
from pathlib import Path

def get_audio_duration(audio_path):
    """Get the duration of an audio file in seconds."""
    try:
        with wave.open(str(audio_path), 'rb') as audio_file:
            frames = audio_file.getnframes()
            sample_rate = audio_file.getframerate()
            duration = frames / float(sample_rate)
            return duration
    except Exception as e:
        print(f"Error reading audio file {audio_path}: {e}")
        return None

def parse_textgrid(textgrid_path):
    """Parse a TextGrid file and return its structure."""
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Extract file-level xmin and xmax
    xmin_match = re.search(r'^xmin = ([\d.]+)', content, re.MULTILINE)
    xmax_match = re.search(r'^xmax = ([\d.]+)', content, re.MULTILINE)

    if not xmin_match or not xmax_match:
        raise ValueError(f"Could not find xmin/xmax in {textgrid_path}")

    original_xmin = float(xmin_match.group(1))
    original_xmax = float(xmax_match.group(1))

    return content, original_xmin, original_xmax

def extend_textgrid(textgrid_content, original_xmin, original_xmax, audio_duration):
    """Extend TextGrid content to cover full audio duration."""

    # Replace file-level xmin and xmax
    textgrid_content = re.sub(r'^xmin = [\d.]+', f'xmin = 0.0', textgrid_content, flags=re.MULTILINE)
    textgrid_content = re.sub(r'^xmax = [\d.]+', f'xmax = {float(audio_duration)}', textgrid_content, flags=re.MULTILINE)

    # Find all tiers and extend them
    tier_pattern = r'(item \[\d+\]:\s+class = "IntervalTier"\s+name = "[^"]+"\s+)xmin = [\d.]+\s+xmax = [\d.]+(\s+intervals: size = )(\d+)'

    def replace_tier_header(match):
        prefix = match.group(1)
        middle = match.group(2)
        interval_count = int(match.group(3))

        # We'll calculate the actual new count when processing intervals
        # For now, use a placeholder that will be updated later
        return f"{prefix}xmin = 0.0\n        xmax = {float(audio_duration)}{middle}PLACEHOLDER_COUNT"

    textgrid_content = re.sub(tier_pattern, replace_tier_header, textgrid_content)

    # Find and modify intervals within each tier
    tier_pattern_full = r'(item \[\d+\]:\s+class = "IntervalTier"[^}]*?intervals: size = )PLACEHOLDER_COUNT([^}]*?)(?=item \[\d+\]:|$)'

    def process_tier(match):
        tier_prefix = match.group(1)
        tier_intervals_content = match.group(2)

        # Extract tier name for debugging
        tier_name_match = re.search(r'name = "([^"]+)"', tier_prefix)
        tier_name = tier_name_match.group(1) if tier_name_match else "unknown"

        # Find all intervals in this tier
        interval_pattern = r'intervals \[(\d+)\]:\s+xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"'
        intervals = re.findall(interval_pattern, tier_intervals_content)

        if not intervals:
            return f"{tier_prefix}0{tier_intervals_content}"

        # Create new intervals list
        new_intervals = []
        interval_index = 1

        # Always ensure we start at time 0
        first_interval_start = float(intervals[0][1]) if intervals else original_xmin

        # Add empty interval at the beginning if first interval doesn't start at 0
        if first_interval_start > 0.001:  # Small tolerance for floating point
            new_intervals.append((interval_index, 0, first_interval_start, ""))
            interval_index += 1

        # Add existing intervals
        for old_idx, xmin, xmax, text in intervals:
            new_intervals.append((interval_index, float(xmin), float(xmax), text))
            interval_index += 1

        # Always ensure we end at audio duration
        last_interval_end = float(intervals[-1][2]) if intervals else original_xmax

        # Add empty interval at the end if last interval doesn't reach audio duration
        if last_interval_end < audio_duration - 0.001:  # Small tolerance for floating point
            new_intervals.append((interval_index, last_interval_end, audio_duration, ""))
        elif abs(last_interval_end - audio_duration) > 0.001:
            # If the last interval extends beyond audio duration, adjust it
            if new_intervals:
                last_idx, last_xmin, last_xmax, last_text = new_intervals[-1]
                new_intervals[-1] = (last_idx, last_xmin, audio_duration, last_text)

        # Reconstruct the intervals section
        intervals_text = ""
        for new_idx, xmin, xmax, text in new_intervals:
            intervals_text += f'        intervals [{new_idx}]:\n'
            intervals_text += f'            xmin = {float(xmin)}\n'
            intervals_text += f'            xmax = {float(xmax)}\n'
            intervals_text += f'            text = "{text}"\n'

        return f"{tier_prefix}{len(new_intervals)}\n{intervals_text}"

    modified_content = re.sub(tier_pattern_full, process_tier, textgrid_content, flags=re.DOTALL)

    return modified_content

def process_directory(input_dir, output_dir):
    """Process all subdirectories and extend TextGrid files."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Create output directory
    output_path.mkdir(exist_ok=True)

    processed_count = 0
    error_count = 0

    # Process each subdirectory
    for subdir in input_path.iterdir():
        if not subdir.is_dir():
            continue

        print(f"Processing {subdir.name}...")

        # Create corresponding output subdirectory
        output_subdir = output_path / subdir.name
        output_subdir.mkdir(exist_ok=True)

        # Copy audio files
        audio_input_dir = subdir / "all_audios"
        textgrid_input_dir = subdir / "all_textgrids"

        if not audio_input_dir.exists() or not textgrid_input_dir.exists():
            print(f"Skipping {subdir.name} - missing audio or textgrid directory")
            continue

        # Create output subdirectories
        audio_output_dir = output_subdir / "all_audios"
        textgrid_output_dir = output_subdir / "all_textgrids"
        audio_output_dir.mkdir(exist_ok=True)
        textgrid_output_dir.mkdir(exist_ok=True)

        # Copy all audio files
        for audio_file in audio_input_dir.glob("*.wav"):
            shutil.copy2(audio_file, audio_output_dir / audio_file.name)

        # Process TextGrid files
        for textgrid_file in textgrid_input_dir.glob("*.TextGrid"):
            try:
                # Find corresponding audio file
                audio_name = textgrid_file.stem + ".wav"
                audio_path = audio_input_dir / audio_name

                if not audio_path.exists():
                    print(f"Warning: No matching audio file for {textgrid_file.name}")
                    continue

                # Get audio duration
                audio_duration = get_audio_duration(audio_path)
                if audio_duration is None:
                    error_count += 1
                    continue

                # Parse TextGrid
                textgrid_content, original_xmin, original_xmax = parse_textgrid(textgrid_file)

                # Always process to ensure proper empty intervals at boundaries

                # Extend TextGrid
                extended_content = extend_textgrid(textgrid_content, original_xmin, original_xmax, audio_duration)

                # Write extended TextGrid
                output_textgrid_path = textgrid_output_dir / textgrid_file.name
                with open(output_textgrid_path, 'w', encoding='utf-8') as f:
                    f.write(extended_content)

                print(f"  Processed {textgrid_file.name}: {original_xmin:.3f}-{original_xmax:.3f} -> 0.0-{audio_duration:.3f} (ensured complete coverage)")
                processed_count += 1

            except Exception as e:
                print(f"Error processing {textgrid_file.name}: {e}")
                error_count += 1

    print(f"\nProcessing complete!")
    print(f"Successfully processed: {processed_count} files")
    print(f"Errors: {error_count} files")

if __name__ == "__main__":
    input_directory = "Input"
    output_directory = "Output"

    if not os.path.exists(input_directory):
        print(f"Input directory '{input_directory}' not found!")
        exit(1)

    print(f"Extending TextGrid files from '{input_directory}' to '{output_directory}'...")
    process_directory(input_directory, output_directory)