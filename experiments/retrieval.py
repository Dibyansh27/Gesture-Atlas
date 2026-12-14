"""Small, hand-written English retrieval check. Each query targets a gesture timeline."""
import argparse
import json
from pathlib import Path

from gesture_atlas.search import PHRASES, REVISION, semantic_index
from gesture_atlas.timeline import Event

CASES = {
    "palm": ["Show me the flat hand", "When are all five fingers open?"],
    "fist": ["Find the balled up hand", "When are all fingers clenched?"],
    "peace": ["A V made with two fingers", "Find the victory gesture"],
    "like": ["A thumb pointing to the ceiling", "Find the thumbs-up moment"],
    "dislike": ["When was the thumb facing the ground?", "Find the thumbs-down sign"],
    "one": ["Only the forefinger is up", "Pointing upward with the index finger"],
    "call": ["Where is the telephone gesture?", "A hand shaped like a phone"],
    "ok": ["Find a ring formed by two fingers", "The okay symbol"],
    "left_raised": ["Lifting the left arm", "Left hand held above shoulder level"],
    "right_raised": ["Lifting the right arm", "Right hand held above shoulder level"],
    "both_raised": ["Two arms in the air", "When were both hands held up high?"],
}


def evaluate():
    index = semantic_index()
    spans = [Event(i, i+1, label, 1, 4) for i, label in enumerate(PHRASES)]
    rows = []
    for label, queries in CASES.items():
        for query in queries:
            hits = index.retrieve(query, spans)
            pred = hits[0][0].label if hits else None
            rows.append({"query": query, "expected": label, "retrieved": pred})
    return {"revision": REVISION, "queries": len(rows),
            "top1_with_abstention": sum(r["expected"] == r["retrieved"] for r in rows) / len(rows),
            "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    content = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
