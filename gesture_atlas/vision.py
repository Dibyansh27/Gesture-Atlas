from dataclasses import replace
import math

import cv2
import mediapipe as mp
import numpy as np

from .model import GestureModel
from .posture import wrist_elevation
from .timeline import Sample


def rgb_frame(frame):
    height, width = frame.shape[:2]
    if max(height, width) > 960:
        factor = 960 / max(height, width)
        frame = cv2.resize(frame, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def recognize_hand(rgb, tracker, model):
    result = tracker.process(rgb)
    hands = [np.array([(p.x, p.y) for p in hand.landmark]) for hand in result.multi_hand_landmarks or []]
    points = max(hands, key=lambda h: np.prod(np.ptp(h, axis=0)), default=None)
    label, score = model.classify(points)
    return label, score, points.tolist() if points is not None else None


def observe(frame, tracker, pose_tracker, model):
    rgb = rgb_frame(frame)
    hand = recognize_hand(rgb, tracker, model)
    body = pose_tracker.process(rgb).pose_landmarks
    pose, visibility = wrist_elevation(body.landmark if body else None)
    return (*hand, pose, visibility)


def analyze(path, model, sample_hz=6, limit_seconds=None):
    if not math.isfinite(sample_hz) or not 0 < sample_hz <= 60:
        raise ValueError("Sampling rate must be greater than 0 and at most 60 Hz.")
    cap = cv2.VideoCapture(str(path))
    samples = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Unable to read a video with a valid frame rate.")
        stride = max(1, round(fps / sample_hz))
        index = 0
        truncated = False
        with (mp.solutions.hands.Hands(max_num_hands=2) as tracker,
              mp.solutions.pose.Pose() as pose_tracker):
            while cap.grab():
                if limit_seconds is not None and index / fps >= limit_seconds:
                    truncated = True
                    break
                if index % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Video decoding failed at frame {index}.")
                    observation = observe(frame, tracker, pose_tracker, model)
                    samples.append(Sample(index / fps, (index + stride) / fps, *observation))
                index += 1
        if not samples:
            raise ValueError("The video contains no decodable frames.")
        samples[-1] = replace(samples[-1], end=min(index / fps, limit_seconds or math.inf))
        return samples, truncated
    finally:
        cap.release()


def live(camera=0):
    model = GestureModel()
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Camera {camera} could not be opened.")
        with (mp.solutions.hands.Hands(max_num_hands=2) as tracker,
              mp.solutions.pose.Pose() as pose_tracker):
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                label, score, hand, pose, _ = observe(frame, tracker, pose_tracker, model)
                if hand is not None:
                    height, width = frame.shape[:2]
                    for x, y in hand:
                        cv2.circle(frame, (round(x * width), round(y * height)), 3, (90, 240, 190), -1)
                cv2.putText(frame, f"{label}  {score:.0%}", (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (90, 240, 190), 2)
                cv2.putText(frame, pose, (18, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 230, 160), 2)
                cv2.imshow("Gesture Atlas | Q to close", frame)
                if cv2.waitKey(1) & 0xff == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
