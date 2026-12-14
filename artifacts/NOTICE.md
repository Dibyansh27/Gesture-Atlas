# Attribution

The classifier parameters in `gesture-head.npz`, the selected landmark arrays in `replay.json`, and their replay illustrations derive from **HaGRIDv2** by Alexander Kapitanov and the HaGRID authors. This project sampled and normalized the published MediaPipe annotations, fitted a new classifier and shape prototypes, and rendered six static hand examples on a staged timeline. These derived materials are supplied under the same HaGRID public license, with its disclaimer of warranties. The original images and demographic metadata are excluded. [HaGRIDv2 project](https://github.com/hukenovs/hagrid) · [Research paper and authors](https://arxiv.org/abs/2412.01508) · [Upstream license text](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)

The optional language search downloads the Sentence Transformers all-MiniLM-L6-v2 encoder from Hugging Face. Model weights remain in the local Hub cache. [Pinned model and Apache 2.0 license](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The video integration check downloads three Google MediaPipe test photographs into memory and constructs a temporary clip. The JSON report contains the measured events. [MediaPipe project](https://github.com/google-ai-edge/mediapipe)
