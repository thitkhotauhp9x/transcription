# Changelog

## 0.2.0 – M1–M6 implementation

- M1: FFmpeg/FFprobe audio extraction and validation.
- M2: Silero VAD segmentation and source-timeline chunk writing.
- M3: local faster-whisper ASR with word timestamps.
- M4: non-destructive transcript/time validation.
- M5: Vietnamese Wav2Vec2 CTC Viterbi alignment with bounded short windows.
- M6: JSON, TXT, SRT, VTT exporters and end-to-end CLI orchestration.
- Added read-only `vta doctor` dependency diagnostics.
- Added atomic/no-overwrite output publication and temporary-workspace cleanup.
