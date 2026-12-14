"""Local FireRedPunc restoration for unpunctuated FireRedASR2-AED output."""

import logging
import re
import threading

_LOG = logging.getLogger(__name__)


class FireRedPunc:
    def __init__(self, loader=None):
        self._loader = loader or _load
        self._restore = None
        self._lock = threading.Lock()

    def __call__(self, text: str, model_id: str) -> str:
        name = model_id.rstrip("/").rsplit("/", 1)[-1].lower()
        if not text.strip() or name not in {"fireredasr2-aed-mlx", "fireredasr2-aed"}:
            return text
        with self._lock:
            try:
                if self._restore is None:
                    self._restore = self._loader()
                return self._restore(text)
            except Exception as exc:  # noqa: BLE001
                # Avoid repeated downloads after an initialization failure, but
                # do not let a single inference error disable a working session.
                hint = ""
                if self._restore is None:
                    self._restore = str
                    hint = " Check the [mlx] install and model cache, then restart to retry."
                _LOG.warning(
                    "FireRedPunc unavailable (%s); using ASR text.%s",
                    type(exc).__name__, hint,
                )
                return text


_ZH = ("", "，", "。", "？", "！")
_EN = ("", ",", ".", "?", "!")


def _render(text, offsets, predictions):
    """Insert marks without decoding WordPieces back into (lowercased) text."""
    labels = _ZH if re.search(r"[\u3400-\u9fff]", text) else _EN
    out = []
    cursor = 0
    for (start, end), label in zip(offsets, predictions):
        if not label or end <= max(start, cursor) or not text[end - 1].isalnum():
            continue
        if end < len(text):
            if text[end] in ",.?!:;，。？！：；、…'’-/":
                continue
            if text[end - 1:end + 1].isascii() and text[end].isalnum():
                continue  # never punctuate inside a Latin word or number
        out.extend((text[cursor:end], labels[label]))
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _predict(ids, infer):
    # 511 tokens plus CLS fit BERT. Keep context on both sides of each seam
    # without emitting any predictions twice or treating seams as sentence ends.
    context = 32
    start = 0
    while start < len(ids):
        left = max(0, start - context)
        right = min(len(ids), left + 511)
        end = right if right == len(ids) else right - context
        labels = infer(ids[left:right])
        if len(labels) != right - left:
            raise ValueError("Unexpected FireRedPunc output length")
        yield from labels[start - left:end - left]
        start = end


def _load():
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def asset(filename):
        return hf_hub_download(
            "jiangzhuo9357/fireredpunc-onnx", filename,
            revision="21ae0448b33874552d0c69dfcb0f1db45edf3f79", token=False,
        )

    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    cls_id = tokenizer.token_to_id("[CLS]")
    session = ort.InferenceSession(asset("punc.q8w.onnx"), providers=["CPUExecutionProvider"])

    def infer(ids):
        # The export removes the first (CLS) position from its logits. No SEP.
        x = np.array([[cls_id, *ids]], dtype=np.int64)
        logits = session.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0]
        return logits[0].argmax(axis=-1)

    def restore(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return _render(text, tokens.offsets, _predict(tokens.ids, infer))

    return restore
