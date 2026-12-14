import cv2
import numpy as np
import pytest

from gesture_atlas.model import GestureModel
from gesture_atlas.vision import analyze


def test_real_detector_abstains_on_blank_video_and_clips_partial_sample(tmp_path):
    path = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 96))
    assert writer.isOpened()
    try:
        for _ in range(7):
            writer.write(np.zeros((96, 96, 3), dtype=np.uint8))
    finally:
        writer.release()
    samples, truncated = analyze(path, GestureModel(), sample_hz=4)
    assert samples[-1].end == pytest.approx(.7)
    assert {s.label for s in samples} == {"no_hand"}
    assert not truncated
    limited, truncated = analyze(path, GestureModel(), sample_hz=4, limit_seconds=.35)
    assert limited[-1].end == pytest.approx(.35)
    assert truncated


def test_bad_file_is_reported(tmp_path):
    with pytest.raises(ValueError, match="Unable to read"):
        analyze(tmp_path / "missing.mp4", GestureModel())
