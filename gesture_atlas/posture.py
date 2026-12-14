"""Visible wrist elevation cues from MediaPipe's normalized pose landmarks."""
import numpy as np

POSE_NAMES = {"left_raised": "Left wrist raised", "right_raised": "Right wrist raised",
              "both_raised": "Both wrists raised", "arms_lowered": "Wrists below threshold",
              "pose_unavailable": "Pose unavailable"}


def wrist_elevation(landmarks):
    if landmarks is None:
        return "pose_unavailable", 0.0
    anchors = [landmarks[i] for i in (11, 12, 15, 16)]
    values = np.array([[p.x, p.y, p.visibility] for p in anchors])
    visibility = float(values[:, 2].min())
    if not np.isfinite(values).all() or visibility < 0.65:
        return "pose_unavailable", 0.0
    # Normalize the vertical dead band to apparent shoulder span.
    span = float(np.linalg.norm(values[0, :2] - values[1, :2]))
    if span < 0.025:
        return "pose_unavailable", 0.0
    left, right = values[:2, 1] - values[2:, 1] > 0.18 * span
    return (("both_raised" if right else "left_raised") if left else
            ("right_raised" if right else "arms_lowered")), visibility
