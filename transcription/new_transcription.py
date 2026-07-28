"""Verbatim WhisperX transcription of one audio file (pipeline step 1).

Wraps the `whisperx` CLI with the settings used for the balance corpus:
large-v3 model on CUDA, decoding temperature 0.1, Silero VAD (onset 0.05 /
offset 0.30, chosen low so speech onsets are not clipped), 15-s chunks with
batch size 16, wav2vec 2.0 forced alignment (WAV2VEC2_ASR_LARGE_LV60K_960H)
for word-level timestamps, and an initial prompt instructing the model to keep
disfluencies so fillers and backchannels survive in the transcript. See
`description.md` for the rationale behind each setting.
"""

import os
import subprocess


def whisperx_transcription(input_path, output_directory):
    try:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        if not os.access(input_path, os.R_OK):
            raise PermissionError(f"Cannot read input file: {input_path}")

        command = [
            "whisperx", input_path,
            "--output_dir", output_directory,
            "--output_format", "all",
            "--device", "cuda",
            "--language", "en",
            "--model", "large-v3",
            "--vad_method", "silero",
            "--temperature", "0.1",
            "--vad_onset", "0.05",
            "--vad_offset", "0.3",
            "--chunk_size", "15",
            "--condition_on_previous_text", "True",
            "--align_model", "WAV2VEC2_ASR_LARGE_LV60K_960H",
            "--batch_size", "16",
            "--highlight_words", "True",
            "--initial_prompt",
            "Transcribe verbatim and keep disfluencies: uh, um, erm, you know, like, mm-hmm, uh-huh"
        ]

        subprocess.run(command, check=True)

    except Exception as e:
        print(f"Error processing file {input_path}: {str(e)}")
        raise


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python new_transcription.py <input_audio_path> <output_directory>")
        sys.exit(1)

    whisperx_transcription(sys.argv[1], sys.argv[2])
