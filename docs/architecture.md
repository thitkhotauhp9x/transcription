# Architecture and data contracts

## Pipeline

```text
Video/Audio
  └─ M1 FFmpeg extraction → WAV PCM S16LE / mono / 16 kHz
       └─ M2 Silero VAD → speech intervals (source-time offsets)
            └─ M3 faster-whisper → Vietnamese text + segment/word timestamps
                 └─ M4 structural validation → valid transcript or hard failure
                      └─ M5 Vietnamese Wav2Vec2 CTC Viterbi alignment
                           └─ M6 JSON + TXT + SRT + VTT
```

## Contracts

- All internal times are seconds on the original media timeline.
- VAD chunk files are temporary and each chunk retains its original start/end offset.
- ASR timestamps are relative to each chunk and are shifted back to the original timeline immediately.
- Transcript text is preserved. M4 normalizes only for comparison and does not autocorrect words or diacritics.
- M5 aligns the ASR transcript; it cannot prove the transcript is correct or diagnose pronunciation errors.
- M5 groups word timestamps into acoustic windows shorter than 9.8 seconds. The selected model card recommends input audio shorter than 10 seconds.
- Final output files are published only after M1–M5 succeed. Temporary work files are cleaned automatically.
- Existing final output files are never overwritten.

## Model/dependency boundaries

- M1: external FFmpeg/FFprobe executables.
- M2: `silero-vad` + `torch`; audio I/O uses `soundfile`, so torchaudio is not required.
- M3: `faster-whisper` (CTranslate2 backend).
- M4: standard Python.
- M5: `transformers` + `torch` + `numpy` + `soundfile`.
- M6: standard Python.

## Quality limits

The system validates structural consistency and timestamps, not linguistic truth. WER/CER requires a manually verified reference transcript. Forced-alignment timing must be compared with manually annotated Vietnamese samples before using it as research-grade ground truth.
