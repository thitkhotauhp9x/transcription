# Model and dependency compatibility notes

Checked against upstream documentation on 2026-12-18:

- `faster-whisper`: upstream documents Python 3.9+, CTranslate2 inference, CPU INT8 usage, and word-level timestamps. CTranslate2 publishes wheels for macOS ARM64 and Python 3.9+.
- `silero-vad`: the 6.2.x package requires PyTorch. Its bundled audio helpers are optional; this project reads audio with `soundfile` and passes a tensor to Silero, so torchaudio is not a required dependency.
- `transformers`: current installation documentation says it is tested with Python 3.11+ and PyTorch 2.6+.
- `nguyenvulebinh/wav2vec2-base-vietnamese-250h`: the model card describes 16 kHz Vietnamese CTC ASR and recommends input audio shorter than 10 seconds. M5 limits each alignment window to 9.8 seconds including padding.

Upstream references:

- https://github.com/SYSTRAN/faster-whisper
- https://opennmt.net/CTranslate2/installation.html
- https://github.com/snakers4/silero-vad
- https://huggingface.co/docs/transformers/installation
- https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h

## License caution

The Wav2Vec2 model card labels the model with a non-commercial Creative Commons license, while the repository tree also contains a separately named CC-BY-NC-SA-4.0 license file. Verify the exact license text and intended use before commercial use, redistribution, or bundling model weights. This project does not bundle model weights.

## What has not been established

- No claim is made that the chosen ASR model is optimal for every Vietnamese accent or recording condition.
- No measured WER/CER or alignment boundary error exists yet for the user's video.
- Package resolution and real model inference must still be run on the target macOS/Python environment.
