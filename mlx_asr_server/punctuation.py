"""Operator-configured punctuation, defaulting to FireRedPunc for FireRedASR2-AED."""

import importlib
import inspect
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path

_LOG = logging.getLogger(__name__)


def make_punctuator(config: dict) -> Callable[[str, str], str] | None:
    """Build once from trusted operator configuration, never from request data.

    auto restores FireRed AED only; firered forces restoration for any ASR;
    native/off keep the ASR output unchanged. Optional auto/firered `model`
    is a local directory containing tokenizer.json and punc.q8w.onnx.

    custom requires `callable` (installed "package.module:function") and
    accepts an `options` dict. The trusted function runs in-process as
    fn(text, model_id, **options) -> str. Invalid settings raise ValueError;
    inference failures preserve the original transcript.
    """
    if not isinstance(config, dict):
        raise ValueError("punctuation config must be a dict")  # noqa: TRY004
    backend = config.get("backend", "auto")
    if backend == "custom":
        return _custom(config)
    if backend not in ("auto", "firered", "native", "off"):
        raise ValueError("Invalid punctuation backend")
    allowed = {"backend"}
    if backend in ("auto", "firered"):
        allowed.add("model")
    if config.keys() - allowed:
        raise ValueError("Unexpected punctuation settings for this backend")
    if backend in ("native", "off"):
        return None
    force = backend == "firered"
    if "model" not in config:
        return FireRedPunc(force=force)
    model = config["model"]
    if not isinstance(model, (str, Path)) or not str(model).strip() or "://" in str(model):
        raise ValueError("punctuation model must be a local directory")
    bundle = Path(model).expanduser().absolute()
    for filename in ("tokenizer.json", "punc.q8w.onnx"):
        if not (bundle / filename).is_file():
            raise ValueError(f"Missing punctuation model file: {bundle / filename}")
    return FireRedPunc(loader=lambda: _load(bundle), force=force)


def _custom(config):
    if config.keys() - {"backend", "callable", "options"}:
        raise ValueError("Unexpected custom punctuation settings")
    target = config.get("callable")
    module, _, name = target.partition(":") if isinstance(target, str) else ("", "", "")
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Custom punctuation callable must be module:function")
    options = config.get("options", {})
    if not isinstance(options, dict) or options.keys() & {"text", "model_id"}:
        raise ValueError("Invalid custom punctuation options")
    options = options.copy()
    try:
        fn = getattr(importlib.import_module(module), name)
        if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(fn.__call__):
            raise TypeError("Punctuation callable must be synchronous")
        inspect.signature(fn).bind("", "", **options)
    except Exception as exc:
        raise ValueError(f"Cannot configure punctuation callable {target}") from exc

    def restore(text, model_id):
        if not text.strip():
            return text
        try:
            result = fn(text, model_id, **options)
            if not isinstance(result, str) or not result.strip():
                raise ValueError("Expected non-empty text")
            return result
        except Exception as exc:  # noqa: BLE001 - external plugin boundary
            _LOG.warning("Custom punctuation failed (%s); using ASR text.", type(exc).__name__)
            return text

    return restore


class FireRedPunc:
    def __init__(self, loader=None, *, force=False):
        self._force = force
        self._loader = loader or _load
        self._restore = None
        self._lock = threading.Lock()

    def __call__(self, text: str, model_id: str) -> str:
        name = model_id.rstrip("/").rsplit("/", 1)[-1].lower()
        is_aed = name in {"fireredasr2-aed-mlx", "fireredasr2-aed"}
        if not text.strip() or not (self._force or is_aed):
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


def _load(bundle: Path | None = None):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    def asset(filename):
        if bundle is not None:
            return str(bundle / filename)
        from huggingface_hub import hf_hub_download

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
