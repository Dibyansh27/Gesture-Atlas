# Gesture Atlas

**A searchable timeline of hand gestures and raised wrists in video.** Upload a recording, ask “when did two fingers form a V?”, and select a result to inspect its timestamp, landmark trace and model score. The desktop webcam, video CLI and Streamlit app share the same hand classifier.

![Six hand landmark traces and the seven events in the bundled 16-second replay](artifacts/replay-timeline.png)

## Try it

Use Python 3.11 on a desktop or laptop. In the repository directory on Windows, run the following commands. On macOS or Linux, create the environment with `python3.11 -m venv .venv` and substitute `.venv/bin/python` for `.venv\Scripts\python`.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

The **Landmark replay** opens without a camera, account or model download after installation. Choose **By description**, enter **two fingers in a V shape**, then select either matching interval. The replay repeats six real static annotations in a staged sequence. **Upload video** runs both vision tracks on an MP4 or MOV file. The browser accepts up to 64 MB and analyzes the first two minutes. The JSON download includes event boundaries and sampled observations.

The first text search downloads a pinned quantized MiniLM encoder (about 23 MB) and its tokenizer. Subsequent inference runs on the CPU. The gesture filter works offline. When the app runs locally, video processing and queries stay on your machine. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

From an activated environment, these commands run the same pipeline outside the app.

```sh
python -m gesture_atlas demo --output replay.json
python -m gesture_atlas analyze recording.mp4 --sample-hz 6 --output events.json
python -m gesture_atlas live --camera 0
```

## Measured results

| Check | Result |
| --- | --- |
| Hand classifier, before abstention | **0.9935 macro F1** across 4,500 held-out annotated hands from 855 subjects |
| Predictions accepted by the deployed model | **99.66% accuracy** on 4,364 accepted hands, **96.98% coverage** |
| Three unseen gestures, 750 hands | **11.2%** triggered a supported gesture. A score-only gate at matched validation coverage triggered on **49.2%** |
| 375 external rock–paper–scissors photos, including misses and abstentions | **42.4% correct** after wrist alignment and rotation augmentation, up from **2.7%**. The default MediaPipe Gesture Recognizer scored **12.5%** |
| English timestamp retrieval | **20/22** hand-written paraphrases retrieved the intended event type |
| Pixel-to-event integration check | Recovered all three staged intervals and their blank gaps across 54 sampled observations |

The hand benchmark starts with valid landmarks from a balanced HaGRIDv2 subset. The separate photo diagnostic includes detector misses and helped guide the wrist-alignment change. Continuous natural video and raised-wrist accuracy still need labeled evaluation. The preset English queries and still-photo clip are small functional checks. [Evaluation protocol and failure analysis](docs/evaluation.md) · [Raw classifier results](artifacts/evaluation.json) · [External photo diagnostic](artifacts/photo-check.json) · [Retrieval cases](artifacts/retrieval.json) · [Video check](artifacts/video-check.json)

## How it works

1. **Extract visible motion cues.** MediaPipe Hands produces 21 points for each detected hand. The video path follows the largest visible hand by landmark bounding-box area. A separate pose track compares each visible wrist with its shoulder and records left, right or both wrists raised.
2. **Classify and abstain.** Palm-aligned landmarks, finger reach, fingertip distances and three image-direction cues form 60 features. Training includes rotated copies of the training hands. A validation-selected multinomial logistic classifier predicts eight gestures plus a resting hand. A distance check against twelve training prototypes per class can reject a confident prediction whose geometry is unusual.
3. **Build timestamped events.** A contiguous run needs two observations and at least 0.35 seconds of support. Uncertain predictions and missing detections break a hand event. The pose track runs independently. The app shows classifier scores for hands and landmark visibility for pose evidence in the exported report.
4. **Retrieve the evidence.** The quantized ONNX MiniLM encoder maps English queries and gesture descriptions into 384-dimensional vectors. Cosine similarity selects an event type. Results link to intervals where that type was observed. A query for an absent type returns no intervals.

The hand vocabulary covers open palm, closed fist, thumbs up, thumbs down, one finger, peace, OK and call me. The model reports visible geometry. Gesture meaning can depend on culture and context.

## Reproduce the experiments

Install `requirements-dev.txt` in the same environment. Download the official annotation archive (about 719 MB) for retraining. Images are unnecessary. The shipped model runs immediately. [HaGRIDv2 annotations](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip) · [Data and derived artifact terms](artifacts/NOTICE.md)

```sh
python -m pip install -r requirements-dev.txt
python -m experiments.train annotations.zip --output reproduced
python -m experiments.retrieval --output retrieval-check.json
python -m experiments.video_check --output video-check.json
python -m pytest -q
```

## Related work

[My original webcam classifier](https://github.com/Dibyansh27/ML-Body-Language-Decoder) uses a different set of labels, evaluation and landmark features. The experiments above cover Gesture Atlas only.
