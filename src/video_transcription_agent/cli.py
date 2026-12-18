"""Command-line interface for the local transcription agent."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from video_transcription_agent import __version__
from video_transcription_agent.errors import VTAError
from video_transcription_agent.doctor import environment_report
from video_transcription_agent.media.extractor import extract_audio
from video_transcription_agent.pipeline import run_pipeline


def _print_result(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print("Hoàn thành pipeline.")
    summary_keys = (
        "source", "audio", "duration_seconds", "speech_segments",
        "transcript_segments", "word_count",
    )
    for key in summary_keys:
        if key in result:
            print(f"{key:20}: {result[key]}")
    status = "PASS" if result.get("validation", {}).get("valid") else "FAIL"
    print(f"validation          : {status}")
    if result.get("exports"):
        print("Exports:")
        for kind, path in result["exports"].items():
            print(f"  {kind.upper():5}: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vta", description="AI Video Transcription Agent – local-first CLI"
    )
    parser.add_argument("--version", action="version", version=f"vta {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="M1: trích xuất WAV mono 16 kHz")
    extract.add_argument("input", type=Path)
    extract.add_argument("-o", "--output", type=Path)
    extract.add_argument("--json", action="store_true")

    commands.add_parser("doctor", help="Kiểm tra dependency và tương thích runtime (read-only)")

    transcribe = commands.add_parser("transcribe", help="M1–M6: tạo transcript và phụ đề")
    transcribe.add_argument("input", type=Path)
    transcribe.add_argument("-O", "--output-dir", type=Path, help="Thư mục lưu audio và transcript")
    transcribe.add_argument(
        "--model", default="small", help="faster-whisper model size/path (default: small)"
    )
    transcribe.add_argument("--language", default="vi", help="Mã ngôn ngữ Whisper (default: vi)")
    transcribe.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    transcribe.add_argument("--compute-type", default="int8", help="Ví dụ: int8, float16, float32")
    transcribe.add_argument("--vad-threshold", type=float, default=0.5)
    transcribe.add_argument("--aligner-model", default="nguyenvulebinh/wav2vec2-base-vietnamese-250h")
    transcribe.add_argument("--no-align", action="store_true", help="Bỏ M5; giữ timestamp word-level từ ASR")
    transcribe.add_argument("--json", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            report = environment_report()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ready_for_full_pipeline"] else 1
        if args.command == "extract":
            result = extract_audio(args.input, args.output)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print("Đã trích xuất và kiểm tra audio thành công.")
                for key, value in result.items():
                    print(f"{key:20}: {value}")
            return 0
        if args.command == "transcribe":
            if not 0.0 < args.vad_threshold < 1.0:
                parser.error("--vad-threshold phải nằm trong khoảng (0, 1).")
            result = run_pipeline(
                args.input, output_dir=args.output_dir, model_size=args.model,
                language=args.language, device=args.device, compute_type=args.compute_type,
                vad_threshold=args.vad_threshold, align=not args.no_align,
                aligner_model=args.aligner_model,
            )
            _print_result(result, args.json)
            return 0
    except VTAError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Đã hủy theo yêu cầu người dùng.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
