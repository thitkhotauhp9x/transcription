from video_transcription_agent.cli import build_parser


def test_extract_arguments_are_parsed():
    args = build_parser().parse_args(["extract", "sample.mp4", "--json"])
    assert args.command == "extract"
    assert str(args.input) == "sample.mp4"
    assert args.json is True
