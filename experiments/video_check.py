"""Exercise the pixel-to-event pipeline on three public MediaPipe test photographs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

import cv2
import numpy as np

from gesture_atlas.model import GestureModel
from gesture_atlas.timeline import export
from gesture_atlas.vision import analyze

PHOTOS = [
    ("victory.jpg", "peace", "84cb8853e3df614e0cb5c93a25e3e2f38ea5e4f92fd428ee7d867ed3479d5764"),
    ("pointing_up.jpg", "one", "ecf8ca2611d08fa25948a4fc10710af9120e88243a54da6356bacea17ff3e36e"),
    ("thumb_up.jpg", "like", "5d673c081ab13b8a1812269ff57047066f9c33c07db5f4178089e8cb3fdc0291"),
]


def run(folder):
    path = folder / "gesture-check.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (384, 384))
    if not video.isOpened():
        raise RuntimeError("MPEG-4 encoder unavailable.")
    expected = []
    try:
        for name, label, digest in PHOTOS:
            url = f"https://storage.googleapis.com/mediapipe-assets/{name}"
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected source image checksum for {name}")
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            image = cv2.resize(image, (384, 384))
            for _ in range(24):
                video.write(image)
            expected.extend([label] * 12)
            for _ in range(12):
                video.write(np.zeros_like(image))
            expected.extend(["no_hand"] * 6)
    finally:
        video.release()
    start = perf_counter()
    samples, limited = analyze(path, GestureModel())
    elapsed = perf_counter() - start
    if len(samples) != len(expected):
        raise ValueError("Unexpected video sampling cadence.")
    report = export(samples, path.name, limited)
    return {"fixture": "Three MediaPipe still photos held for 2 s each, with 1 s blank gaps.",
            "platform": platform.platform(), "cpu": platform.processor(), "wall_seconds": round(elapsed, 4),
            "observations": len(samples), "matches_fixture_label": sum(s.label == y for s, y in zip(samples, expected)),
            "expected_events": ["peace", "one", "like"], "detected_events": report["events"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = run(Path(tmp))
    content = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
