# Method: Audio Transcription Procedure

## Speech-to-Text Transcription

Audio recordings were transcribed using WhisperX (Bain et al., 2023), an extended implementation of OpenAI's Whisper automatic speech recognition system (Radford et al., 2023). The `large-v3` model was selected for transcription to maximize recognition accuracy. All processing was performed on a CUDA-enabled GPU.

To preserve the verbatim nature of participants' speech, the transcription system was configured with an explicit initial prompt instructing the model to "transcribe verbatim and keep disfluencies: uh, um, erm, you know, like, mm-hmm, uh-huh." This ensured that filled pauses, hesitation markers, discourse markers, and backchannel responses were retained in the transcript rather than being smoothed over by the language model. A low decoding temperature of 0.1 was used to minimize hallucination and maximize fidelity to the acoustic signal. The `condition_on_previous_text` parameter was enabled, allowing the model to use preceding context for more coherent decoding across segments.

Voice activity detection (VAD) was performed using the Silero VAD model with an onset threshold of 0.05 and an offset threshold of 0.30. The low onset threshold was chosen to detect speech segments aggressively, reducing the risk of clipping speech onsets, which is particularly important for capturing the beginnings of disfluent utterances. Audio was processed in chunks of 15 seconds with a batch size of 16 segments.

## Word-Level Alignment

Following initial transcription, word-level temporal alignment was performed using the `WAV2VEC2_ASR_LARGE_LV60K_960H` model (Baevski et al., 2020) via WhisperX's forced alignment module. This step produced precise start and end timestamps for each individual word in the transcript, enabling subsequent time-locked analyses.

## Speaker Diarization

Speaker identification was performed using a stereo-channel volume comparison method. Because each participant's microphone was recorded on a separate stereo channel (left and right), the root mean square (RMS) amplitude of each channel was computed for the time window corresponding to each transcribed word. Each word was then attributed to the speaker whose channel exhibited the higher RMS value during that interval. A small epsilon value (1e-10) was added to both channels to prevent division-by-zero errors.

Speaker roles (clue-giver vs. guesser) were assigned based on the experimental design. In Trials 12--21 and 34--43, the speaker on the right channel (Speaker 2) served as the clue-giver and the speaker on the left channel (Speaker 1) served as the guesser. In Trials 23--32 and 45--54, these roles were reversed. This mapping was derived from the counterbalanced trial structure of the experimental paradigm.

## Post-Processing and Annotation

Transcription outputs were exported as structured JSON files containing segment-level and word-level timestamps, confidence scores, and speaker labels. These were further processed into Praat TextGrid format (Boersma & Weenink, 2024) for manual inspection and acoustic analysis.

During TextGrid generation, three annotation tiers were created: one for the clue-giver, one for the guesser, and a noise tier — initially empty — used during manual correction to annotate non-speech vocalizations and recording artefacts. Adjacent word intervals separated by gaps shorter than 200 ms were merged into single intervals to form natural speech units, and their corresponding text was concatenated. Gaps equal to or exceeding 200 ms between intervals were marked with a `<pause>` label, enabling systematic identification of within-turn and between-turn silences. Pause insertion was applied only to the speech tiers; background tiers were preserved as-is, and speech-like content that had been placed on a background tier was relocated to the temporally closest speech tier. As a final step, every tier was extended to span the full audio duration by inserting empty intervals before the first and after the last annotated interval, producing well-formed TextGrids for manual verification in Praat.

## Batch Processing

All audio files across experimental sessions were processed using an automated batch pipeline. The system scanned input directories for supported audio formats (.wav, .mp3, .m4a, .flac), checked for pre-existing transcription outputs to avoid redundant processing, and retained only the JSON transcription files while cleaning up intermediate outputs (.txt, .srt, .vtt, .tsv). Processing statistics (total files, successes, failures) were logged upon completion.

## Software

All transcription and processing scripts were implemented in Python 3.11. Key dependencies included WhisperX for speech recognition and alignment, PyTorch for GPU-accelerated inference, librosa (McFee et al., 2015) for audio loading and signal processing, and NumPy for numerical computation. Transcription was performed on a system equipped with an NVIDIA CUDA-capable GPU.

## References

Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *Advances in Neural Information Processing Systems*, *33*, 12449--12460.

Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). WhisperX: Time-accurate speech transcription of long-form audio. *INTERSPEECH 2023*.

Boersma, P., & Weenink, D. (2024). Praat: Doing phonetics by computer [Computer software]. http://www.praat.org/

McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18--24.

Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *Proceedings of the 40th International Conference on Machine Learning*, 28492--28518.
