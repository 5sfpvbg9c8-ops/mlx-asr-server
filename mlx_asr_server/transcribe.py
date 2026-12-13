"""MLX model backends.

Every supported model is a `mlx-audio` STT checkpoint, so loading and inference
are the same two calls for all of them; only the model id differs. Models are
loaded lazily and kept resident, because first-load dominates latency.
"""

from __future__ import annotations

import threading
import time

DEFAULT_MODEL = "mlx-community/Fun-ASR-Nano-2512"
DEFAULT_SYSTEM_PROMPT = (
    "The speech is colloquial Mandarin and frequently mixes in English terms "
    "and product names. Keep English words and acronyms in Latin script and "
    "write numbers as ASCII digits."
)


class ModelRegistry:
    """Loads STT checkpoints on demand and reuses them across requests."""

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
            t0 = time.time()
            self._models[model_id] = load_model(model_id)
            self._log({"evt": "model_loaded", "model": model_id,
                       "s": round(time.time() - t0, 1)})
        return self._models[model_id]

    def transcribe(self, audio_path: str, model_id: str = "") -> str:
        from mlx_audio.stt.generate import generate_transcription
        mid = model_id or self.default_model
        out = f"{self.workdir}/last.txt"
        with self._lock:
            result = generate_transcription(
                model=self.load(mid),
                audio=audio_path,
                verbose=False,
                output_path=out,
                format="txt",
                system_prompt=self.system_prompt,
                hotwords=self.hotwords,
            )
        return (getattr(result, "text", None) or "").strip()
