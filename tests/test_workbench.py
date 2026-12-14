from types import SimpleNamespace

import numpy as np
import pytest

from gesture_atlas.model import GestureModel, features, read_report
from gesture_atlas.posture import wrist_elevation
from gesture_atlas.search import SemanticIndex
from gesture_atlas.timeline import Sample, demo, events, export


def test_features_invariant_to_translation_scale_and_horizontal_reflection():
    hand = np.random.default_rng(2).random((21, 2))
    np.testing.assert_allclose(features(hand), features(hand * [-2, 2] + [4, -3]), atol=1e-12)


def test_wrist_rotation_preserves_shape_and_updates_direction_cues():
    hand = np.random.default_rng(27).random((21, 2))
    rotated = hand @ [[0, -1], [1, 0]]
    upright, sideways = features(hand)[0], features(rotated)[0]
    np.testing.assert_allclose(upright[:57], sideways[:57], atol=1e-12)
    assert not np.allclose(upright[57:], sideways[57:])


@pytest.mark.parametrize("bad", [np.zeros((21, 2)), np.zeros((21, 3)), np.full((21, 2), np.nan)])
def test_malformed_landmarks(bad):
    with pytest.raises(ValueError):
        features(bad)


def test_shipped_model_replay_and_export():
    model = GestureModel()
    rows = demo(model)
    spans = events(rows)
    assert [e.label for e in spans] == ["palm", "fist", "peace", "like", "ok", "one", "peace"]
    report = export(rows, "test")
    assert "points" not in report["observations"][0]
    assert report["events"][-1]["end"] == rows[-1].end
    assert model.classify(None) == ("no_hand", 0.0)


def test_gaps_abstention_and_independent_pose_track():
    rows = [Sample(0, .2, "peace", .9, pose="left_raised", pose_visibility=.8),
            Sample(.2, .4, "uncertain", .4, pose="left_raised", pose_visibility=.9),
            Sample(.7, .9, "peace", .8), Sample(.9, 1.1, "peace", 1),
            Sample(2, 2.2, "peace", .9)]
    spans = events(rows)
    assert [(e.track, e.start, e.end) for e in spans] == [("pose", 0, .4), ("hand", .7, 1.1)]
    assert spans[0].mean_score == pytest.approx(.85)


def test_low_visibility_and_single_raised_arm():
    landmarks = [SimpleNamespace(x=.4, y=.5, visibility=.9) for _ in range(33)]
    landmarks[12].x = .7
    landmarks[15].y = .25
    assert wrist_elevation(landmarks)[0] == "left_raised"
    landmarks[16].visibility = .3
    assert wrist_elevation(landmarks)[0] == "pose_unavailable"


def test_absent_gesture_has_no_search_results():
    index = SemanticIndex.__new__(SemanticIndex)
    index.keys = ["peace", "palm"]
    index.vectors = np.eye(2)
    index.encode = lambda _: np.array([[1., 0.]])
    spans = events([Sample(0, .5, "palm", .99), Sample(.5, 1., "palm", .98)])
    assert index.retrieve("victory", spans) == []


def test_stored_evaluation_matches_bundle():
    report = read_report()
    assert report["labels"] == GestureModel().labels
    assert sum(map(sum, report["confusion"])) == report["splits"]["test"]["hands"]
    assert report["subject_overlap"] == 0
