"""Evaluate the frozen pipeline on the three positive classes of Google's RPS sample."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

from gesture_atlas.model import MODEL, GestureModel
from gesture_atlas.vision import recognize_hand, rgb_frame

SOURCE = "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip"
HASH = "869156b6e40854d508b016c0da22b7899f08d3cefb115c4de0d12a07b7a3afd6"
MAPPING = {"rock": "fist", "paper": "palm", "scissors": "peace"}
REFERENCE_HASH = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
REFERENCE_LABELS = {"Closed_Fist": "fist", "Open_Palm": "palm", "Victory": "peace"}


def evaluate(path, model_path, reference_task=None):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("Unexpected sample archive. See SOURCE for the benchmark version.")
    model = GestureModel(model_path)
    counts = {label: Counter() for label in MAPPING.values()}
    baseline = {label: Counter() for label in MAPPING.values()}
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(path))
        tracker = resources.enter_context(mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2))
        reference = None
        if reference_task:
            payload = reference_task.read_bytes()
            if hashlib.sha256(payload).hexdigest() != REFERENCE_HASH:
                raise ValueError("Unrecognized reference task bundle.")
            options = mp.tasks.vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=payload), num_hands=2)
            reference = resources.enter_context(mp.tasks.vision.GestureRecognizer.create_from_options(options))
        for member in sorted(archive.namelist()):
            key = PurePosixPath(member)
            name = key.parent.name
            if name not in MAPPING or key.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
                continue
            frame = cv2.imdecode(np.frombuffer(archive.read(member), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Invalid benchmark image: {member}")
            rgb = rgb_frame(frame)
            label, _, _ = recognize_hand(rgb, tracker, model)
            counts[MAPPING[name]][label] += 1
            if reference is not None:
                result = reference.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                top = "no_hand"
                if result.gestures:
                    sizes = [np.ptp([p.x for p in hand]) * np.ptp([p.y for p in hand])
                             for hand in result.hand_landmarks]
                    category = result.gestures[int(np.argmax(sizes))][0].category_name
                    top = REFERENCE_LABELS.get(category, category)
                baseline[MAPPING[name]][top] += 1
    total = sum(sum(c.values()) for c in counts.values())
    correct = sum(c[label] for label, c in counts.items())
    missed = sum(c["no_hand"] for c in counts.values())
    uncertain = sum(c["uncertain"] for c in counts.values())
    report = {"source": SOURCE, "sha256": HASH, "mapping": MAPPING, "images": total,
            "correct": correct, "top1_including_misses_and_abstentions": correct / total,
            "no_hand": missed, "uncertain": uncertain, "predictions_by_truth": counts}
    if reference_task:
        ref_correct = sum(c[label] for label, c in baseline.items())
        report["mediapipe_default_reference"] = {"task_sha256": REFERENCE_HASH, "correct": ref_correct,
            "top1_including_misses": ref_correct / total, "predictions_by_truth": baseline}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--reference-task", type=Path, help="also score the official MediaPipe v1 Gesture Recognizer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(evaluate(args.archive, args.model, args.reference_task), indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
