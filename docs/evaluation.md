# Evaluation and failure analysis

## Data and split integrity

The experiment samples the published HaGRIDv2 annotation ZIP. The archive SHA-256 is `ca27a177cc9f061e92d59f6a7d9b1b10fe2ee8289ab5f2068cde6ab197d2a286`. The seed is 27. Each row is one labeled hand with 21 finite two-dimensional landmarks. Background examples come from secondary hands labeled `no_gesture` in the same eight gesture files. Empty, degenerate and unaligned annotations are excluded. The report records the number skipped before sampling. [HaGRIDv2 authors and official split description](https://github.com/hukenovs/hagrid) · [Source archive](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip)

| Official split | Hands per class | Total hands | Distinct subjects |
| --- | ---: | ---: | ---: |
| Training | 1,800 | 16,200 | 5,970 |
| Validation | 350 | 3,150 | 567 |
| Test | 500 | 4,500 | 855 |

Sampling runs within each official split and class after sorting the image IDs. The experiment checks for subject and image overlap between every pair of partitions and fails on a collision. Sampling equalizes class frequencies. The resulting accuracy and coverage depend on that choice.

## Choosing a model

The 60 features include 42 coordinates aligned to the wrist-to-middle-knuckle axis, five finger reach measurements, ten fingertip distances, and three vertical direction cues. The shape features remove translation, scale, reflection and in-plane rotation. The direction cues preserve the distinction between thumbs up and thumbs down. Each training hand contributes one additional rotated copy. One-finger and thumb directions receive tilts of at most 15 degrees. The other classes receive rotations up to 180 degrees. The scaler and class prototypes are fitted on training hands.

| Candidate | Validation macro F1 |
| --- | ---: |
| Multinomial logistic regression | 0.99271 |
| ReLU multilayer perceptron, 64 and 32 hidden units | 0.99239 |

The higher validation score selected logistic regression. The deployed 54,599-byte NumPy archive holds its weights, feature scaler, labels and rejection parameters. Training checks the exported model's probabilities against scikit-learn using an absolute tolerance of 1e-9. The test confusion matrix and per-class precision, recall and F1 are available in the evaluation tab and report. [Evaluation report](../artifacts/evaluation.json)

## When to abstain

The first selection rule maximizes validation coverage at a minimum of 97% accepted accuracy. All validation hands together already cleared that target, so the selected probability floor was zero. The second rule compares each input to the closest of 12 k-means prototypes for its proposed class. The class-specific cutoff is the 97.5th percentile of that distance among **correctly classified validation** hands. This guard produced the abstentions in this run.

On the held-out in-vocabulary set the head classified 4,471 of 4,500 hands correctly before abstention. The deployed gate accepted 4,364 and correctly classified 4,349 of those. Scores are model outputs. They have no separate probability-calibration guarantee.

The open-set challenge uses 250 test hands each from `four`, `rock` and `three`. Those classes were excluded from fitting and threshold selection. A false activation means the system accepted any of the eight positive hand gestures. Predicting the background class or abstaining produces no activation.

| Gate | Known test hands accepted | Unseen hands activated |
| --- | ---: | ---: |
| Probability only (cutoff 0.9483, matched validation coverage) | 97.22% | 49.2% |
| Deployed prototype gate | 96.98% | 11.2% |

Four extended fingers were hardest, activating a known gesture on 19.2% of examples. Rock activated on 13.6% and three on 0.8%. These rates apply to the three measured categories. The result leaves other unsupported poses and camera conditions open for study.

## Transfer to sideways hands

The first version mirrored wrist-centered coordinates while retaining the camera's axes. On 375 Google rock–paper–scissors sample photos it recognized just 10. Viewing the photos revealed a frequent sideways wrist orientation. We changed the feature frame and augmented only the HaGRID training split. The same photo set became a development diagnostic once its failure guided the redesign.

| End-to-end system | Correct out of 375 |
| --- | ---: |
| Initial image-axis classifier and prototype gate | 10 (2.7%) |
| Google's pretrained MediaPipe Gesture Recognizer v1 with default settings | 47 (12.5%) |
| Deployed palm-aligned classifier and prototype gate | 159 (42.4%) |

Each positive folder supplies 125 images. Rock maps to closed fist, paper to open palm and scissors to peace. Every missed hand, abstention and wrong class counts as an error. The 125 examples in the upstream `none` folder have no single equivalent across the two vocabularies and are excluded. Both systems run in static-image mode on the same pixels and select the largest hand. On the final system, 16 hands were missed and 154 predictions were uncertain. Fists remained the hardest shape, with 14 correct out of 125. The custom model has a broader range of accepted hand orientations and its false activation rate on the HaGRID unseen-gesture challenge increased from 4.0% to 11.2%.

To reproduce, download the two files below and run the photo check. The script verifies both checksums. Its comparison with the public recognizer applies to these three gesture labels and photos. [Google photo archive](https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip) · [Google reference model](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task) · [Initial predictions](../artifacts/photo-baseline.json) · [Final results and reference predictions](../artifacts/photo-check.json)

```sh
python -m experiments.photo_check rps_data_sample.zip --reference-task gesture_recognizer.task --output photo-check.json
```

## Video and language checks

The video check downloads three checksum-pinned MediaPipe test photos, holds each for two seconds and inserts one-second blank gaps. It runs OpenCV decoding, both MediaPipe trackers, the classifier and event aggregation on the encoded MP4. All 54 observations matched the fixture labels, with peace at 0–2 s, one finger at 3–5 s and thumbs up at 6–8 s. The report records CPU and wall time for the machine that ran it. [Fixture generator](../experiments/video_check.py) · [Measured output](../artifacts/video-check.json)

MiniLM retrieval is checked with 22 hand-written English paraphrases across eleven event types on a timeline containing all eleven. The top match must pass cosine similarity 0.37 and have an event in the recording. Twenty queries returned the expected type. “Show me the flat hand” matched one finger, and “A thumb pointing to the ceiling” matched thumbs down. The exact gesture filter is available when direction matters. [All queries and predictions](../artifacts/retrieval.json)

## Operating limits

- The chosen hand can change when a second hand moves closer. There is no person identity tracking. Wrist elevation requires both wrists and shoulders to pass the visibility check.
- HaGRID supplies normalized image coordinates. Viewpoint, aspect ratio, occlusion and motion blur can change geometry or prevent detection. Pose elevation is a geometric heuristic with no accuracy estimate on a labeled body-pose benchmark.
- Video samples are timestamped from the reported FPS. Variable-frame-rate recordings can drift. Events shorter than the sampling interval or the persistence requirement may disappear.
- The built-in replay is constructed from six correctly classified static test examples. It demonstrates navigation and the output schema. Measuring real-video performance would require labeled continuous recordings.
