# AI Video Transcription Agent

Local-first Python CLI for Vietnamese transcription. The pipeline is split into six independently testable stages:

| Stage | Module | Responsibility |
|---|---|---|
| M1 | `media/` | Extract and normalize audio to WAV PCM S16LE, mono, 16 kHz |
| M2 | `vad/` | Silero VAD, speech intervals, chunk files with source-time offsets |
| M3 | `asr/` | Local faster-whisper ASR with word timestamps |
| M4 | `validation/` | Validate transcript/time consistency without silently editing words |
| M5 | `alignment/` | Vietnamese Wav2Vec2 CTC Viterbi forced alignment at character/word level |
| M6 | `export/` | JSON, TXT, SRT, WebVTT export and CLI orchestration |

No hosted API is called. Model weights may be downloaded from their model repositories on first use and cached locally; subsequent runs can use the cache. To guarantee offline execution, pre-download the model weights before disconnecting from the network.

## System requirements

- Python 3.11–3.14. The local test environment used Python 3.13.5; current PyTorch guidance includes Python 3.10–3.14 and CTranslate2 publishes macOS ARM64 wheels, but the complete Poetry resolution and model inference still need a target-machine test.
- FFmpeg and ffprobe on `PATH`.
- Poetry 2.x or pip.
- CPU supported; CUDA can be selected when compatible drivers and libraries are installed.

## Install

```bash
poetry install --with asr,vad,alignment,dev
```

Or use pip:

```bash
pip install -e .
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## CLI

```bash
vta --help
vta doctor
vta extract input.mp4
vta transcribe input.mp4 --output-dir ./output --model small --language vi
vta transcribe input.mp4 --output-dir ./output --model small --no-align
vta transcribe input.mp4 --device cuda --compute-type float16
```

## Outputs

- `input.16k-mono.wav` – normalized audio.
- `input.transcript.json` – metadata, segments, words, validation and alignment metadata.
- `input.transcript.txt` – plain transcript.
- `input.transcript.srt` – segment-level subtitles.
- `input.transcript.vtt` – WebVTT subtitles.

Existing files are never overwritten.

## Important limits

- ASR estimates what was spoken; it is not ground truth.
- VAD boundaries and Whisper word timestamps are estimates.
- M5 CTC alignment assumes the transcript is correct; it does not diagnose pronunciation errors. It aligns short windows (under 9.8 seconds) based on the selected model's recommendation.
- The selected Wav2Vec2 model declares a non-commercial Creative Commons license. Verify its exact terms before commercial use or redistribution.
- M4 validates structure and timestamps, not linguistic correctness.
- Speaker diarization and MDD tone classification are not included.

## Tests

```bash
pytest -q
ruff check src tests
```

Model-dependent integration tests require downloaded weights and must be run on representative Vietnamese recordings.