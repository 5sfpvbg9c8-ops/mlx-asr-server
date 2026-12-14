import sys
from types import SimpleNamespace

import pytest

from mlx_asr_server.transcribe import DEFAULT_SYSTEM_PROMPT, ModelRegistry


@pytest.fixture
def capture(monkeypatch):
    calls = []

    def generate_transcription(*, model, audio, verbose, output_path, format, **kwargs):
        calls.append((model, audio, kwargs))
        return SimpleNamespace(text=" hello ")

    monkeypatch.setitem(sys.modules, "mlx_audio.stt.generate",
                        SimpleNamespace(generate_transcription=generate_transcription))
    return calls


def test_whisper_language_and_hotwords(capture):
    registry = ModelRegistry(hotwords=["MLX"])

    class Whisper:
        def generate(self, audio, *, language=None, hotwords=None, **decode_options):
            pass

    model = Whisper()
    registry._models["whisper"] = model
    assert registry.transcribe("in.wav", "whisper", language=" EN-us ") == "hello"
    assert capture == [(model, "in.wav", {"language": "en", "hotwords": ["MLX"]})]


class Qwen:
    __module__ = "mlx_audio.stt.models.qwen3_asr.qwen3_asr"

    def generate(self, audio, *, language=None, system_prompt=None, hotwords=None, **kwargs):
        pass


@pytest.mark.parametrize("language, expected", [
    ("ja", "Japanese"), ("zh_CN", "Chinese"), ("yue", "Cantonese"),
    ("auto", None), ("", None),
])
def test_qwen_prompt_language(capture, language, expected):
    registry = ModelRegistry()
    registry._models["local"] = Qwen()
    registry.transcribe("in.wav", "local", language)
    options = capture[0][2]
    assert options.get("language") == expected
    assert options.get("system_prompt") == (DEFAULT_SYSTEM_PROMPT if expected == "Chinese" else None)


def test_parakeet_keeps_auto_detection(capture):
    class Parakeet:
        def generate(self, audio, **kwargs):
            pass

    registry = ModelRegistry(hotwords=["MLX"])
    registry._models["parakeet"] = Parakeet()
    registry.transcribe("in.wav", "parakeet", "fr")
    assert capture[0][2] == {}


def test_configured_prompt_and_hotwords_on_default_model(capture):
    registry = ModelRegistry(default_model="local", system_prompt="Keep names", hotwords=["MLX"])
    registry._models["local"] = Qwen()
    registry.transcribe("in.wav", language="fr")
    assert capture[0][2] == {
        "language": "French", "system_prompt": "Keep names", "hotwords": ["MLX"]
    }


def test_switch_releases_the_previous_model_before_loading(monkeypatch):
    import weakref

    registry = ModelRegistry()
    seen = []

    class Model:
        pass

    def load_model(name):
        if seen:
            assert seen[-1]() is None
        model = Model()
        seen.append(weakref.ref(model))
        return model

    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", SimpleNamespace(load_model=load_model))
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(clear_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=sys.modules["mlx.core"]))
    registry.warmup("foo")
    registry.warmup("foo")
    registry.warmup("bar")
    assert len(seen) == 2 and list(registry._models) == ["bar"]
