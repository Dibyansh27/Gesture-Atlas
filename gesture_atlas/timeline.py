from dataclasses import asdict, dataclass
import json

from .model import ROOT

INACTIVE = {"no_hand", "no_gesture", "uncertain"}


@dataclass(frozen=True)
class Sample:
    start: float
    end: float
    label: str
    score: float
    points: list | None = None
    pose: str = "pose_unavailable"
    pose_visibility: float = 0.0


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    label: str
    mean_score: float
    samples: int
    track: str = "hand"


def events(samples, minimum_seconds=0.35):
    hand = _runs(samples, "hand", minimum_seconds)
    body = _runs(samples, "pose", minimum_seconds)
    return sorted(hand + body, key=lambda span: (span.start, span.track))


def _runs(samples, track, minimum_seconds):
    """Keep contiguous positive runs with at least two supporting observations."""
    from itertools import groupby

    spans = []
    field = "label" if track == "hand" else "pose"
    for label, group in groupby(samples, key=lambda sample: getattr(sample, field)):
        if label in INACTIVE or label in {"pose_unavailable", "arms_lowered"}:
            continue
        run = list(group)
        # A missing sample interval also ends a run, even when the label matches.
        begin = 0
        for stop in range(1, len(run) + 1):
            if stop < len(run) and run[stop].start <= run[stop - 1].end + 1e-6:
                continue
            segment = run[begin:stop]
            start, end = segment[0].start, segment[-1].end
            if len(segment) >= 2 and end - start >= minimum_seconds - 1e-6:
                score = sum(s.score if track == "hand" else s.pose_visibility for s in segment) / len(segment)
                spans.append(Event(start, end, label, score, len(segment), track))
            begin = stop
    return spans


def demo(model):
    poses = json.loads((ROOT / "artifacts" / "replay.json").read_text())
    samples = []
    for label in ("palm", None, "fist", "peace", None, "like", "ok", "one", "peace"):
        points = poses.get(label)
        detected, score = model.classify(points)
        for _ in range(4 if points is None else 8):
            i = len(samples)
            samples.append(Sample(i / 4, (i + 1) / 4, detected, score, points))
    return samples


def export(samples, source, truncated=False):
    return {"schema_version": 1, "source": source, "truncated": truncated,
            "analyzed_seconds": samples[-1].end if samples else 0.0,
            "events": [asdict(e) for e in events(samples)],
            "observations": [{k: v for k, v in asdict(s).items() if k != "points"} for s in samples]}
