"""Retrieve timestamped events by embedding their small gesture vocabulary."""
from functools import lru_cache

import numpy as np
from .posture import POSE_NAMES

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PHRASES = {
    "call": ("call me hand sign", "thumb and pinky extended like a telephone"),
    "dislike": ("thumbs down", "thumb pointing downwards"),
    "fist": ("clenched fist", "closed hand with fingers curled up"),
    "like": ("thumbs up", "a raised thumb giving approval"),
    "ok": ("OK hand sign", "thumb and index finger making a circle"),
    "one": ("index finger pointing up", "one finger raised"),
    "palm": ("open palm", "five fingers spread on an open hand"),
    "peace": ("peace sign", "two fingers making a V for victory"),
    "left_raised": ("left wrist above the shoulder", "left arm raised"),
    "right_raised": ("right wrist above the shoulder", "right arm raised"),
    "both_raised": ("both hands above the shoulders", "both arms raised overhead"),
}
DISPLAY = {"like": "Thumbs up", "dislike": "Thumbs down", "ok": "OK sign", "one": "One finger",
           "fist": "Closed fist", "peace": "Peace sign", "palm": "Open palm", "call": "Call me",
           "no_gesture": "Resting hand", "no_hand": "No hand", "uncertain": "Uncertain", **POSE_NAMES}


class SemanticIndex:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        def fetch(filename):
            return hf_hub_download(MODEL_ID, filename, revision=REVISION)

        self.tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(fetch("onnx/model_quint8_avx2.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.keys = [key for key, phrases in PHRASES.items() for _ in phrases]
        self.vectors = self.encode([phrase for phrases in PHRASES.values() for phrase in phrases])

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        inputs = {"input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                  "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
                  "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64)}
        hidden = self.session.run(None, {i.name: inputs[i.name] for i in self.session.get_inputs()})[0]
        mask = inputs["attention_mask"][:, :, None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)

    def retrieve(self, query, spans, minimum=0.37):
        if not query.strip() or not spans:
            return []
        similarities = self.vectors @ self.encode([query])[0]
        best = int(similarities.argmax())
        label, similarity = self.keys[best], float(similarities[best])
        if similarity < minimum:
            return []
        return [(e, similarity) for e in spans if e.label == label]


@lru_cache(maxsize=1)
def semantic_index():
    return SemanticIndex()
