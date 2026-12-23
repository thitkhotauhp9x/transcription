# Safe test data and regression strategy

## Data boundary

The repository is public. Never commit an original user video, audio recording,
unredacted transcript, identifying filename, or raw application log.

The committed transcript fixtures in `tests/fixtures/transcripts/` are
hand-authored synthetic examples. They are not extracted from a user's media.

The synthetic media generator creates color bars and a 440 Hz tone. It contains
no recorded voice or user content and is intended only for FFmpeg/container
smoke tests. It is not an ASR accuracy benchmark.

## Test layers

| Layer | Input | Purpose | CI |
|---|---|---|---|
| Unit | Python objects | Validate segment/word timestamp rules | Yes |
| Regression | Synthetic JSON fixtures | Reproduce known multilingual timestamp failures | Yes |
| Media smoke | Generated color bars + tone | Verify FFmpeg media generation and file availability | Yes |
| ASR quality | Separately approved, non-sensitive speech corpus | Measure recognition quality | Not enabled by default |

## Generate synthetic media locally

Requires FFmpeg and ffprobe:

```bash
python scripts/generate_synthetic_test_media.py
```

Output is written to `test-data/generated/`, which is ignored by Git.
The files can be used to test media extraction and container wiring, but should
not be passed off as real Chinese speech.

## Adding a real-world media sample

If a real speech sample is needed, create a separate derivative specifically
for testing. Before upload, inspect both audio and video for:
- faces, names, addresses, screens, documents, subtitles, and background details;
- spoken names, phone numbers, account details, and other identifying content;
- embedded metadata, original filenames, and creation/location metadata.

Blurring a face or changing a filename does not anonymize the voice or speech.
Voice alteration can also leave identifying information. Do not upload a sample
unless the user has reviewed and explicitly approved the exact derivative file.
Prefer a short synthetic sample whenever possible.

## Known timestamp regression

`zh_invalid_word_times.json` is a synthetic fixture that intentionally violates
the current M4 word-time bounds. It verifies that M4 reports the invalid word
indices and does not silently rewrite timestamps. It is a regression fixture,
not a representation of the user's private recording.

## Local pre-commit checks

```bash
python -m compileall -q src tests scripts
pytest -q
ruff check src tests scripts
git status --short
```
