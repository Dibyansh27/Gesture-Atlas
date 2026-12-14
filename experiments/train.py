"""Train a portable gesture classifier on the HaGRIDv2 landmark annotation ZIP."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from gesture_atlas.model import GestureModel, ROOT, features, support_distances

GESTURES = ("call", "dislike", "fist", "like", "ok", "one", "palm", "peace")
UNSEEN = ("four", "rock", "three")
CAPS = {"train": 1800, "val": 350, "test": 500}
SEED = 27


def augmented_hands(points, labels):
    """Rotate around the wrist. Direction-sensitive labels get only small tilts."""
    rng = np.random.default_rng(SEED)
    maximum = np.where(np.isin(labels, ["like", "dislike", "one"]), np.pi / 12, np.pi)
    angles = rng.uniform(-1, 1, len(labels)) * maximum
    cos, sin = np.cos(angles), np.sin(angles)
    rotations = np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)
    return (points - points[:, :1]) @ rotations


def load_split(archive, split, gestures, cap, include_rest=True):
    """Sample deterministically across files. Retain split IDs for overlap checks."""
    rng = np.random.default_rng(SEED)
    buckets = {}
    skipped = Counter()
    for name in gestures:
        records = json.loads(archive.read(f"annotations/{split}/{name}.json"))
        for image_id in sorted(records):
            record = records[image_id]
            labels = record["labels"]
            hands = record.get("hand_landmarks") or []
            if len(labels) != len(hands):
                skipped["unaligned_annotation"] += 1
                continue
            for idx, (label, hand) in enumerate(zip(labels, hands)):
                if label != name and not (include_rest and label == "no_gesture"):
                    continue
                points = np.asarray(hand, dtype=float)
                if points.shape != (21, 2) or not np.isfinite(points).all() or np.ptp(points, axis=0).max() < 1e-6:
                    skipped["invalid_hand"] += 1
                    continue
                buckets.setdefault(label, []).append((points, record["user_id"], image_id, idx))
    points, labels, persons, images = [], [], [], []
    for label in sorted(buckets):
        pool = buckets[label]
        for i in rng.choice(len(pool), min(cap, len(pool)), replace=False):
            hand, person, image, _ = pool[i]
            points.append(hand)
            labels.append(label)
            persons.append(person)
            images.append(image)
    expected = set(gestures) | ({"no_gesture"} if include_rest else set())
    if set(labels) != expected or not all(persons):
        raise ValueError(f"Incomplete labels or subject identifiers in {split}.")
    return np.asarray(points), np.array(labels), set(persons), set(images), dict(skipped)


def select_threshold(scores, labels, truth):
    # Fixed selection rule: maximum coverage achieving the target on validation.
    conf = scores.max(axis=1)
    correct = labels[scores.argmax(axis=1)] == truth
    for threshold in np.linspace(0, 0.99, 100):
        keep = conf >= threshold
        if keep.sum() >= 100 and correct[keep].mean() >= 0.97:
            return float(threshold)
    raise ValueError("Validation cannot meet the 97% selective accuracy target.")


def selective(scores, labels, truth, keep):
    return {"coverage": float(keep.mean()), "accepted": int(keep.sum()),
            "accepted_accuracy": float((labels[scores[keep].argmax(axis=1)] == truth[keep]).mean()) if keep.any() else None}


def train(archive_path, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        data = {split: load_split(archive, split, GESTURES, cap) for split, cap in CAPS.items()}
        unknown = load_split(archive, "test", UNSEEN, 250, include_rest=False)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for field in (2, 3):
            if data[left][field] & data[right][field]:
                raise ValueError(f"Overlap between {left} and {right}.")
    if unknown[2] & (data["train"][2] | data["val"][2]):
        raise ValueError("Challenge subjects overlap training or validation.")

    train_points, train_labels = data["train"][:2]
    augmented = augmented_hands(train_points, train_labels)
    train_features = features(np.concatenate((train_points, augmented)))
    scaler = StandardScaler().fit(train_features)
    x = {k: scaler.transform(features(v[0])) for k, v in data.items()}
    y = {k: v[1] for k, v in data.items()}
    x["train"] = scaler.transform(train_features)
    y["train"] = np.tile(train_labels, 2)
    models = {"linear": LogisticRegression(max_iter=600, random_state=SEED),
              "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=180,
                                   random_state=SEED, alpha=0.01)}
    validation = {}
    for name, estimator in models.items():
        estimator.fit(x["train"], y["train"])
        validation[name] = float(f1_score(y["val"], estimator.predict(x["val"]), average="macro"))
    winner = max(validation, key=validation.get)
    model = models[winner]
    classes = model.classes_
    val_scores = model.predict_proba(x["val"])
    cutoff = select_threshold(val_scores, classes, y["val"])
    centers = np.stack([KMeans(n_clusters=12, n_init=3, random_state=SEED)
                        .fit(x["train"][y["train"] == label]).cluster_centers_ for label in classes])
    val_idx = val_scores.argmax(axis=1)
    val_dist = support_distances(x["val"], val_idx, centers)
    radii = np.array([np.quantile(val_dist[(val_idx == i) & (y["val"] == label)], 0.975)
                      for i, label in enumerate(classes)])
    val_keep = (val_scores.max(axis=1) >= cutoff) & (val_dist <= radii[val_idx])
    weights = model.coefs_ if winner == "mlp" else [model.coef_.T]
    biases = model.intercepts_ if winner == "mlp" else [model.intercept_]
    path = output / "gesture-head.npz"
    np.savez_compressed(path, labels=classes, threshold=cutoff, depth=len(weights),
                        mean=scaler.mean_, scale=scaler.scale_, centers=centers, radii=radii,
                        **{f"w{i}": w for i, w in enumerate(weights)},
                        **{f"b{i}": b for i, b in enumerate(biases)})
    deployed = GestureModel(path)
    scores, keep = deployed.decisions(data["test"][0])
    np.testing.assert_allclose(scores, model.predict_proba(x["test"]), atol=1e-9)
    pred = classes[scores.argmax(axis=1)]
    ood_scores, ood_keep = deployed.decisions(unknown[0])
    ood_positive = classes[ood_scores.argmax(axis=1)] != "no_gesture"
    ood_events = ood_keep & ood_positive
    # Compare with a score-only gate at the same validation coverage.
    matched_cutoff = float(np.quantile(val_scores.max(axis=1), 1 - val_keep.mean()))
    matched_ood = (ood_scores.max(axis=1) >= matched_cutoff) & ood_positive
    split_info = {k: {"hands": len(v[1]), "subjects": len(v[2]), "images": len(v[3]),
                      "per_class": dict(Counter(v[1])), "skipped_before_sampling": v[4]} for k, v in data.items()}
    with archive_path.open("rb") as f:
        source_hash = hashlib.file_digest(f, "sha256").hexdigest()
    report = {"source_archive_sha256": source_hash, "seed": SEED, "sklearn": sklearn.__version__,
              "splits": split_info, "subject_overlap": 0, "validation_macro_f1": validation,
              "winner": winner, "threshold": cutoff, "validation_selective": selective(val_scores, classes, y["val"], val_keep),
              "labels": classes.tolist(), "test": classification_report(y["test"], pred, output_dict=True),
              "confusion": confusion_matrix(y["test"], pred, labels=classes).tolist(),
              "test_selective": selective(scores, classes, y["test"], keep),
              "unseen": {"labels": list(UNSEEN), "hands": len(ood_events), "accepted_as_gesture": float(ood_events.mean()),
                         "per_gesture": {k: float(ood_events[unknown[1] == k].mean()) for k in UNSEEN},
                         "score_only_matched_val_coverage": {"cutoff": matched_cutoff,
                            "accepted_as_gesture": float(matched_ood.mean()),
                            "test_coverage": float((scores.max(axis=1) >= matched_cutoff).mean())}},
              "model_bytes": path.stat().st_size}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Individual static held-out examples power the annotated landmark replay.
    replay = {}
    for label in ("palm", "fist", "peace", "like", "ok", "one"):
        idx = np.where((y["test"] == label) & (pred == label) & keep)[0][0]
        replay[label] = data["test"][0][idx].round(7).tolist()
    (output / "replay.json").write_text(json.dumps(replay) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("winner", "validation_macro_f1", "test_selective", "unseen")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.archive, args.output)
