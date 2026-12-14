"""MLX model backends.

Every supported model is a `mlx-audio` STT checkpoint, so loading and inference
are the same two calls for all of them; only the model id differs. Models are
loaded lazily; only the most recently used speech model stays resident.
"""

from __future__ import annotations

import gc
import inspect
import threading
import time

DEFAULT_MODEL = "mlx-community/Fun-ASR-Nano-2512"
DEFAULT_SYSTEM_PROMPT = (
    "The speech is colloquial Mandarin and frequently mixes in English terms "
    "and product names. Keep English words and acronyms in Latin script and "
    "write numbers as ASCII digits."
)


# Qwen3 writes the language name verbatim into its decoder prefix, unlike
# Whisper and Fun-ASR, which accept ISO codes directly.
_QWEN_LANGUAGES = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "fa": "Persian",
    "fi": "Finnish", "fr": "French", "hi": "Hindi", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "ms": "Malay", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sv": "Swedish", "th": "Thai",
    "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese", "yue": "Cantonese",
    "zh": "Chinese", "mk": "Macedonian",
}


class ModelRegistry:
    """Keep one STT checkpoint warm across consecutive requests."""

    def __init__(self, default_model: str = DEFAULT_MODEL,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 hotwords: list[str] | None = None,
                 workdir: str = ".",
                 log: callable | None = None):
        self.default_model = default_model
        self.system_prompt = system_prompt
        self.hotwords = hotwords or None
        self.workdir = workdir
        self._log = log or (lambda obj: None)
        self._models: dict[str, object] = {}
        # MLX generation is not reentrant: concurrent decode on one model is
        # slower and can trip on shared cache state. Requests queue instead.
        self._lock = threading.Lock()

    def warmup(self, model_id: str | None = None) -> None:
        self.load(model_id or self.default_model)

    def load(self, model_id: str):
        if model_id not in self._models:
            from mlx_audio.stt.utils import load_model

            if self._models:
                import mlx.core as mx

                self._models.clear()
                gc.collect()
                mx.clear_cache()
            t0 = time.time()
            self._models[model_id] = load_model(model_id)
            self._log({"evt": "model_loaded", "model": model_id,
                       "s": round(time.time() - t0, 1)})
        return self._models[model_id]

    def transcribe(self, audio_path: str, model_id: str = "", language: str = "") -> str:
        """Use an ISO language hint when supported; empty or 'auto' leaves detection unbiased."""
        from mlx_audio.stt.generate import generate_transcription
        mid = model_id or self.default_model
        out = f"{self.workdir}/last.txt"
        code = language.strip().lower().replace("_", "-").split("-", 1)[0]
        options: dict[str, object] = {"hotwords": self.hotwords}
        if code == "zh" or self.system_prompt != DEFAULT_SYSTEM_PROMPT:
            options["system_prompt"] = self.system_prompt
        with self._lock:
            model = self.load(mid)
            # **kwargs alone does not imply support (e.g. Parakeet).
            parameters = inspect.signature(model.generate).parameters
            if code and code != "auto":
                if "qwen3_asr" in type(model).__module__:
                    options["language"] = _QWEN_LANGUAGES.get(code, code)
                else:
                    options["language"] = code
            result = generate_transcription(
                model=model,
                audio=audio_path,
                verbose=False,
                output_path=out,
                format="txt",
                **{k: v for k, v in options.items() if k in parameters},
            )
        return (getattr(result, "text", None) or "").strip()
