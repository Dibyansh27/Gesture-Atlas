import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from gesture_atlas.model import GestureModel, ROOT, read_report
from gesture_atlas.search import DISPLAY, semantic_index
from gesture_atlas.timeline import demo, events, export
from gesture_atlas.view import skeleton

st.set_page_config(page_title="Gesture Atlas", page_icon="🖐️", layout="wide")


@st.cache_resource
def model():
    return GestureModel()


def seek(key, samples, start):
    st.session_state[key] = min(range(len(samples)), key=lambda i: abs(samples[i].start - start))


def evaluate():
    report = read_report()
    test = report["test"]
    st.subheader("Held-out hand classification")
    cols = st.columns(3)
    cols[0].metric("Macro F1", f"{test['macro avg']['f1-score']:.3f}")
    cols[1].metric("Held-out hands", f"{report['splits']['test']['hands']:,}")
    cols[2].metric("Held-out subjects", f"{report['splits']['test']['subjects']:,}")
    st.caption("Balanced sample of usable HaGRIDv2 hand landmarks. Each subject belongs to one official split.")
    labels = report["labels"]
    st.dataframe(pd.DataFrame({DISPLAY[label]: test[label] for label in labels}).T,
                 use_container_width=True)
    with st.expander("Confusion matrix and failure modes"):
        st.write("Rows show annotated classes. Columns show predictions before abstention.")
        names = [DISPLAY[k] for k in labels]
        st.dataframe(pd.DataFrame(report["confusion"], index=names, columns=names))
        ood = report["unseen"]
        baseline = ood["score_only_matched_val_coverage"]["accepted_as_gesture"]
        st.write(f"Among {ood['hands']} hands from three unseen gestures, the prototype gate activated on "
                 f"{ood['accepted_as_gesture']:.1%}. Using classifier scores alone activated on {baseline:.1%} "
                 "at matched validation coverage.")
    st.subheader("From pixels to a gesture")
    photos = json.loads((ROOT / "artifacts" / "photo-check.json").read_text())
    st.write(f"The deployed system recognized {photos['correct']} of {photos['images']} external "
             "rock–paper–scissors photos. This diagnostic includes detector misses and abstentions. "
             "Sideways fists remain difficult.")
    st.caption("The photo set informed the wrist-alignment redesign. Pose cues and natural video event timing still need labeled evaluation.")


def review(samples, source, truncated, clip=None):
    spans = events(samples)
    key = f"frame_{source}"
    duration = samples[-1].end
    cols = st.columns(3)
    cols[0].metric("Analyzed", f"{duration:.1f} s")
    cols[1].metric("Gesture and pose events", len(spans))
    cols[2].metric("Hand detected", f"{sum(s.end-s.start for s in samples if s.label != 'no_hand') / duration:.0%}")
    if truncated:
        st.info("Showing the first 120 seconds. The CLI can process the full file.")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Observation")
        if len(samples) > 1:
            i = st.slider("Sample", 0, len(samples)-1, key=key)
        else:
            i = 0
        sample = samples[i]
        st.image(skeleton(sample), use_container_width=True)
        st.write(f"**{DISPLAY[sample.label]}** · {sample.start:.2f}–{sample.end:.2f} s")
        if sample.points is not None:
            st.caption(f"Hand classifier score {sample.score:.1%}")
        if clip is not None:
            st.caption(DISPLAY[sample.pose])
            st.video(clip, format="video/quicktime" if clip.name.lower().endswith(".mov") else "video/mp4",
                     start_time=int(sample.start))
    with right:
        st.subheader("Find a moment")
        mode = st.radio("Search mode", ["By gesture", "By description"], horizontal=True, label_visibility="collapsed")
        if mode == "By gesture":
            options = list(dict.fromkeys(e.label for e in spans))
            label = st.selectbox("Gesture or pose", ["all", *options], format_func=lambda k: DISPLAY.get(k, "All events"))
            hits = [e for e in spans if label == "all" or e.label == label]
        else:
            with st.form("description_search"):
                query = st.text_input("Describe a movement", placeholder="Two fingers in a V shape")
                submitted = st.form_submit_button("Find timestamps")
            if submitted:
                st.session_state["query"] = query.strip()
            hits = []
            if st.session_state.get("query"):
                try:
                    with st.spinner("Searching gesture descriptions with MiniLM…"):
                        hits = [e for e, _ in semantic_index().retrieve(st.session_state["query"], spans)]
                except (ImportError, OSError, RuntimeError) as exc:
                    st.warning(f"Semantic search is unavailable. Use By gesture or install the search dependencies. {exc}")
            else:
                st.caption("First search downloads the pinned MiniLM encoder. Later searches run locally.")
        if not hits and (mode == "By gesture" or st.session_state.get("query")):
            st.caption("No matching events.")
        for e in hits:
            st.button(f"{e.start:05.2f}–{e.end:05.2f} s   ·   {DISPLAY[e.label]}",
                      key=f"event_{e.track}_{e.start}", on_click=seek, args=(key, samples, e.start),
                      use_container_width=True)
    st.download_button("Download event report", json.dumps(export(samples, clip.name if clip else source, truncated), indent=2),
                       "gesture-events.json", "application/json")


st.title("Gesture Atlas")
st.write("Find hand gestures and raised wrists in a recording, then jump to the frames that support each result.")
source = st.sidebar.radio("Input", ["Landmark replay", "Upload video"])
st.sidebar.caption("Video analysis runs on the machine hosting this app.")
inspect, benchmark = st.tabs(["Timeline", "Model evaluation"])
with benchmark:
    evaluate()
with inspect:
    if source == "Landmark replay":
        st.caption("A staged timeline repeats six real held-out hand annotations. Scrub through it or select an event.")
        review(demo(model()), "landmark replay", False)
    else:
        uploaded = st.file_uploader("Choose an MP4 or MOV video", type=["mp4", "mov"])
        if uploaded is not None:
            digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
            if st.button("Analyze video", type="primary"):
                from gesture_atlas.vision import analyze
                try:
                    with TemporaryDirectory() as tmp, st.spinner("Tracking hands and pose…"):
                        path = Path(tmp) / ("clip" + Path(uploaded.name).suffix)
                        path.write_bytes(uploaded.getbuffer())
                        observations, limited = analyze(path, model(), limit_seconds=120)
                    st.session_state["result"] = (digest, observations, limited)
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not analyze the video. {exc}")
            result = st.session_state.get("result")
            if result and result[0] == digest:
                review(result[1], digest, result[2], uploaded)
