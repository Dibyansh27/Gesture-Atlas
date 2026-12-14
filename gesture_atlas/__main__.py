import argparse
import json
from pathlib import Path

from .model import GestureModel
from .timeline import demo, export


def main():
    parser = argparse.ArgumentParser(description="Gesture Atlas | timestamped hand gesture recognition")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("demo", help="analyze the bundled landmark replay")
    replay.add_argument("--output", type=Path)
    video = commands.add_parser("analyze", help="analyze a local video")
    video.add_argument("video", type=Path)
    video.add_argument("--sample-hz", type=float, default=6)
    video.add_argument("--output", type=Path)
    camera = commands.add_parser("live", help="run live desktop recognition")
    camera.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if args.command == "live":
        from .vision import live
        live(args.camera)
        return
    if args.command == "demo":
        result = export(demo(GestureModel()), "landmark replay")
    else:
        from .vision import analyze
        samples, truncated = analyze(args.video, GestureModel(), args.sample_hz)
        result = export(samples, args.video.name, truncated)
    content = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
