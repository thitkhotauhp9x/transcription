# M1–M6 acceptance checklist

| KPI | Acceptance condition | Automated evidence | Manual evidence still required |
|---|---|---|---|
| M1 | WAV PCM S16LE, mono, 16 kHz; source preserved | FFmpeg/FFprobe integration tests | Verify on target macOS machine |
| M2 | VAD intervals valid and chunk offsets retained | Chunk writer tests | Real Silero model on representative speech/noise |
| M3 | Local ASR text and word timestamps shifted to source timeline | Mocked adapter test | Real Whisper model and Vietnamese reference transcript |
| M4 | Invalid times/empty text are reported; diacritics preserved | Validation unit tests | Human linguistic review |
| M5 | CTC path valid, repeated tokens handled, windows bounded | Synthetic CTC tests | Real model alignment and manual boundary comparison |
| M6 | JSON/TXT/SRT/VTT created without overwrite | Export tests + mocked pipeline test | Open output in target applications |

## Release gate

Do not describe the system as research-validated until real model inference has been run on a labeled Vietnamese test set and WER/CER plus alignment boundary error have been measured.
