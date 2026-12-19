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

## Run with Docker (recommended)

You do not need Python, Poetry, FFmpeg, or the model packages installed on the host. Docker runs the CLI in a container. The published image supports `linux/amd64` and `linux/arm64` (including Apple Silicon Macs).

### 1. Install Docker

Install and start Docker Desktop, then verify:

```bash
docker version
```

### 2. Add this function to `~/.zshrc`

Copy the complete function below into your `~/.zshrc`. It pulls the configured image before each run, mounts the current directory for output, mounts the input file's parent directory at `/input` (read-only), and keeps downloaded model weights in a persistent host cache. The input file may be specified by a relative or absolute path, including a path outside the current directory.

```zsh
vta-docker() {
  emulate -L zsh

  local image="${VTA_DOCKER_IMAGE:-ghcr.io/thitkhotauhp9x/transcription:latest}"
  local input="${1:-}"
  local input_abs input_dir input_name
  local cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/vta-models"

  if ! command -v docker >/dev/null 2>&1; then
    print -u2 "Error: Docker is not installed or not available in PATH."
    return 127
  fi

  if [[ -z "$input" || ! -f "$input" ]]; then
    print -u2 "Usage: vta-docker <video-or-audio-file> [vta options]"
    return 2
  fi

  # Resolve relative paths and paths containing spaces before mounting the file.
  input_abs="${input:A}"
  input_dir="${input_abs:h}"
  input_name="${input_abs:t}"

  if ! docker info >/dev/null 2>&1; then
    print -u2 "Error: Docker daemon is not running."
    return 1
  fi

  mkdir -p "$cache_dir" || return 1

  print "Pulling image: $image"
  docker pull "$image" || return $?

  # The first argument is the input file, not a vta option.
  shift

  docker run --rm --init \
    --user "$(id -u):$(id -g)" \
    --volume "$PWD:/workspace" \
    --volume "$input_dir:/input:ro" \
    --volume "$cache_dir:/models" \
    --workdir /workspace \
    --env HOME=/tmp \
    --env HF_HOME=/models/huggingface \
    --env TORCH_HOME=/models/torch \
    --env XDG_CACHE_HOME=/models/cache \
    "$image" \
    transcribe "/input/$input_name" \
    --output-dir /workspace/transcription-output \
    "$@"
}
```

Reload the shell configuration:

```zsh
source ~/.zshrc
```

### 3. Transcribe a file

Run from the directory where you want `transcription-output/` to be created. The input file can be elsewhere:

```zsh
vta-docker lecture.mp4
```

Pass additional CLI options after the input:

```zsh
vta-docker lecture.mp4 --model small --language vi --no-align
vta-docker lecture.mp4 --model medium --device cpu --compute-type int8
```

Results are written to `./transcription-output/` under your current directory. The input is also mounted at `/input` as read-only. The application reads the source media and does not modify it. Model downloads persist in `~/.cache/vta-models` and are reused by later runs. The first run may take longer because the model weights need to be downloaded.

To use another image, set `VTA_DOCKER_IMAGE` before calling the function:

```zsh
export VTA_DOCKER_IMAGE=ghcr.io/thitkhotauhp9x/transcription:v0.2.0
```

**Registry note:** GitHub Actions publishes `latest` when changes reach the repository's default branch, and publishes version tags such as `v0.2.0`. The GHCR package must be set to **Public** for unauthenticated `docker pull`. If it remains private, authenticate once with `docker login ghcr.io` using a GitHub token that has `read:packages`.

### Build the image locally (optional)

```bash
docker build -t vta:local .
docker run --rm vta:local --help
```

## CLI (without Docker)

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
