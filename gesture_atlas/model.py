import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "gesture-head.npz"
TIPS = np.array([4, 8, 12, 16, 20])
KNUCKLES = np.array([2, 5, 9, 13, 17])
PAIRS = np.triu_indices(5, k=1)


def features(points, palm_aligned=True):
    """Map one or more 21-point hands into wrist-relative shape features."""
    hands = np.asarray(points, dtype=np.float64)
    if hands.shape[-2:] != (21, 2) or not np.isfinite(hands).all():
        raise ValueError("Expected 21 finite (x, y) landmark pairs per hand.")
    local = hands.reshape(-1, 21, 2).copy()
    local -= local[:, :1].copy()
    radius = np.linalg.norm(local, axis=2).max(axis=1)
    if (radius < 1e-6).any():
        raise ValueError("Hand landmarks have zero extent.")
    local /= radius[:, None, None]
    # Preserve vertical thumb and palm cues for direction-sensitive signs.
    orientation = np.empty((len(local), 0))
    if palm_aligned:
        orientation = np.column_stack((local[:, 4, 1], local[:, 4, 1] - local[:, 2, 1], local[:, 9, 1]))
        # Express finger shape in the palm's coordinate system.
        palm = local[:, 9].copy()
        palm /= np.maximum(np.linalg.norm(palm, axis=1, keepdims=True), 1e-8)
        along = (local * palm[:, None, :]).sum(axis=2)
        across = local[:, :, 0] * palm[:, None, 1] - local[:, :, 1] * palm[:, None, 0]
        local = np.stack((across, -along), axis=2)
        local[:, 9, 0] = 0.0
    direction = np.where(local[:, 5, 0] >= local[:, 17, 0], 1, -1)
    local[:, :, 0] *= direction[:, None]
    tips = local[:, TIPS]
    gaps = tips[:, PAIRS[0]] - tips[:, PAIRS[1]]
    reach = np.linalg.norm(tips - local[:, KNUCKLES], axis=2)
    return np.column_stack((local.reshape(len(local), -1), reach, np.linalg.norm(gaps, axis=2), orientation))


class GestureModel:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as bundle:
            self.labels = bundle["labels"].tolist()
            self.threshold = float(bundle["threshold"])
            self.mean = bundle["mean"]
            self.scale = bundle["scale"]
            self.centers = bundle["centers"]
            self.radii = bundle["radii"]
            self.layers = [(bundle[f"w{i}"], bundle[f"b{i}"]) for i in range(int(bundle["depth"]))]

    def probabilities(self, points):
        values = self._transform(points)
        return self._forward(values)

    def _transform(self, points):
        return (features(points, palm_aligned=self.mean.size == 60) - self.mean) / self.scale

    def _forward(self, values):
        for i, (weights, bias) in enumerate(self.layers):
            values = values @ weights + bias
            if i + 1 < len(self.layers):
                values = np.maximum(values, 0)
        exp = np.exp(values - values.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def decisions(self, points):
        x = self._transform(points)
        scores = self._forward(x)
        winners = scores.argmax(axis=1)
        accepted = ((scores.max(axis=1) >= self.threshold) &
                    (support_distances(x, winners, self.centers) <= self.radii[winners]))
        return scores, accepted

    def classify(self, points):
        if points is None:
            return "no_hand", 0.0
        batch, accepted = self.decisions(points)
        scores = batch[0]
        top = int(scores.argmax())
        score = float(scores[top])
        return (self.labels[top] if accepted[0] else "uncertain"), score


def support_distances(x, predicted, centers):
    # Compare a hand only against prototypes of its proposed class.
    return np.linalg.norm(x[:, None, :] - centers[predicted], axis=-1).min(axis=1)


def read_report():
    return json.loads((ROOT / "artifacts" / "evaluation.json").read_text(encoding="utf-8"))
