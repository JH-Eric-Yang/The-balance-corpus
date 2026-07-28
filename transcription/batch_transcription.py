"""Batch WhisperX transcription over all sessions (pipeline step 1, batch mode).

Scans `input_audio/<session>/all_audios/` for audio files, transcribes each
with `new_transcription.whisperx_transcription`, keeps only the word-level
JSON output in `Output/` (intermediate .txt/.srt/.vtt/.tsv files are deleted),
and skips files whose JSON already exists so interrupted runs can resume.
"""

import os
import shutil
from new_transcription import whisperx_transcription


def batch_process_audio(input_base_dir="input_audio", output_dir="Output"):
    temp_dir = "temp_whisperx"

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    audio_extensions = ('.wav', '.mp3', '.m4a', '.flac')

    total_files = 0
    processed_files = 0
    failed_files = 0

    # Count total audio files first
    for subfolder in os.listdir(input_base_dir):
        subfolder_path = os.path.join(input_base_dir, subfolder)
        if os.path.isdir(subfolder_path):
            all_audios_path = os.path.join(subfolder_path, "all_audios")
            if os.path.exists(all_audios_path):
                for filename in os.listdir(all_audios_path):
                    if filename.lower().endswith(audio_extensions):
                        total_files += 1

    print(f"Found {total_files} audio files to process")

    # Process each subfolder
    for subfolder in os.listdir(input_base_dir):
        subfolder_path = os.path.join(input_base_dir, subfolder)

        if not os.path.isdir(subfolder_path):
            continue

        all_audios_path = os.path.join(subfolder_path, "all_audios")

        if not os.path.exists(all_audios_path):
            print(f"Skipping {subfolder}: no 'all_audios' directory found")
            continue

        print(f"\nProcessing subfolder: {subfolder}")

        for filename in os.listdir(all_audios_path):
            if not filename.lower().endswith(audio_extensions):
                continue

            audio_file_path = os.path.join(all_audios_path, filename)

            # Check if JSON already exists in output directory
            json_filename = os.path.splitext(filename)[0] + ".json"
            output_json_path = os.path.join(output_dir, json_filename)

            if os.path.exists(output_json_path):
                print(f"  Skipping {filename} - JSON already exists")
                processed_files += 1
                continue

            print(f"  Processing {filename} ({processed_files + 1}/{total_files})")

            try:
                whisperx_transcription(audio_file_path, temp_dir)

                temp_json_path = os.path.join(temp_dir, os.path.splitext(filename)[0] + ".json")

                if os.path.exists(temp_json_path):
                    shutil.move(temp_json_path, output_json_path)
                    print(f"    Successfully processed: {filename}")
                    processed_files += 1

                    # Clean up other temporary files
                    base_name = os.path.splitext(filename)[0]
                    for ext in ['.txt', '.srt', '.vtt', '.tsv']:
                        temp_file = os.path.join(temp_dir, base_name + ext)
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                else:
                    print(f"    JSON file not created for: {filename}")
                    failed_files += 1

            except Exception as e:
                print(f"    Failed to process {filename}: {str(e)}")
                failed_files += 1

    # Clean up temp directory
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    print(f"\n{'='*50}")
    print(f"Processing complete!")
    print(f"Total files found: {total_files}")
    print(f"Successfully processed: {processed_files}")
    print(f"Failed: {failed_files}")
    print(f"JSON files saved in: {output_dir}")


if __name__ == "__main__":
    batch_process_audio()
