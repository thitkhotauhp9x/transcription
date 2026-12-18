# Verification report – 0.2.0

Date: 2026-12-18

## Automated checks

| Check | Result | Evidence |
|---|---|---|
| Unit/integration suite | PASS | `PYTHONPATH=src pytest -q` → 20 passed |
| Python bytecode compilation | PASS | `python -m compileall -q src tests` |
| `pyproject.toml` syntax | PASS | parsed with Python `tomllib` |
| CLI help | PASS | `python -m video_transcription_agent.cli --help` |
| Dependency doctor | NOT READY | FFmpeg, FFprobe, NumPy, SoundFile, Torch available; model packages missing |
| Ruff lint | NOT RUN | Ruff is not installed in this execution environment |
| Poetry installation/build | NOT RUN | Poetry and poetry-core are not installed in this execution environment |

## Real-media M1 check

Input: uploaded MP4 supplied in the conversation.

Output: `vta_m1_validation.wav`

- Duration: 176.680625 seconds
- Codec: `pcm_s16le`
- Sample format: `s16`
- Sample rate: 16,000 Hz
- Channels: 1
- Size: 5,653,858 bytes
- FFprobe validation: PASS
- Source file was not modified.

## Model-dependent checks not executed

The environment does not contain `silero-vad`, `faster-whisper`, or `transformers`. An attempt to install them failed because package-index DNS/network access was unavailable. Therefore:

- M2 was tested for chunk materialization and timestamp-offset preservation, but not with real Silero inference.
- M3 was tested with a mocked faster-whisper adapter, but not with Whisper model inference.
- M5 was tested with synthetic CTC logits and alignment windows, but not with the downloaded Vietnamese Wav2Vec2 model.
- M1–M6 orchestration and M6 exporters were tested with mocked model stages.

The complete real-model pipeline is not yet runtime-accepted. Run `vta doctor`, install all groups, then execute on a labeled Vietnamese audio sample before research use.
