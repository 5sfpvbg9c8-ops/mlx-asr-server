"""Exercise routing without downloading model weights in CI."""

import sys
import warnings
from types import SimpleNamespace

import pytest

from mlx_asr_server import punctuation
from mlx_asr_server.transcribe import DEFAULT_MODEL

AED = "mlx-community/FireRedASR2-AED-mlx"


def test_custom_requires_synchronous_callable(monkeypatch):
    async def restore(text, model_id):
        return text

    monkeypatch.setitem(sys.modules, "async_plugin", SimpleNamespace(restore=restore))
    with pytest.raises(ValueError):
        punctuation.make_punctuator({"backend": "custom", "callable": "async_plugin:restore"})


def test_custom_is_bound_at_startup_and_preserves_transcripts(monkeypatch, caplog):
    def plugin(text, model_id, *, suffix):
        if text == "failure":
            raise RuntimeError("private transcript")
        if text in ("none", "blank"):
            return None if text == "none" else "  "
        return text + model_id + suffix

    module = SimpleNamespace(restore=plugin)
    monkeypatch.setitem(sys.modules, "local.plugins", module)
    options = {"suffix": "!"}
    restore = punctuation.make_punctuator({
        "backend": "custom", "callable": "local.plugins:restore", "options": options,
    })
    module.restore = None
    options.clear()
    for text in (" ", "failure", "none", "blank"):
        assert restore(text, AED) == text
    assert "private transcript" not in caplog.text
    assert restore("hi", "other:plugin") == "hiother:plugin!"


@pytest.mark.parametrize("settings", [
    {}, {"callable": "https://example.org:restore"}, {"callable": "./plugin.py:restore"},
    {"callable": "sys:path"}, {"callable": "sys:missing"}, {"callable": "absent_pkg:restore"},
    {"callable": "math:sqrt"}, {"callable": "builtins:print", "options": []},
    {"callable": "builtins:print", "options": {"text": "override"}},
])
def test_invalid_plugin_fails_at_configuration(settings):
    with pytest.raises(ValueError):
        punctuation.make_punctuator({"backend": "custom", **settings})


@pytest.mark.parametrize("backend", ["auto", "firered"])
def test_local_bundle_without_hub(tmp_path, monkeypatch, backend):
    config = {"backend": backend, "model": str(tmp_path)}
    tokenizer = tmp_path / "tokenizer.json"
    graph = tmp_path / "punc.q8w.onnx"
    tokenizer.touch()
    with pytest.raises(ValueError, match="punc.q8w.onnx"):
        punctuation.make_punctuator(config)
    graph.touch()
    paths = []

    def load_tokenizer(path):
        paths.append(path)
        return SimpleNamespace(token_to_id=lambda token: 0)

    def load_session(path, providers):
        paths.append(path)
        raise OSError("broken local graph")

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=load_session))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(
        Tokenizer=SimpleNamespace(from_file=load_tokenizer)))
    restore = punctuation.make_punctuator(config)
    assert not paths
    assert restore("hi", AED) == "hi"
    assert paths == [str(tokenizer), str(graph)]
    for model in ("", None, "https://example.org/weights", "owner/repo", 42):
        with pytest.raises(ValueError):
            punctuation.make_punctuator({"model": model})


def test_factory_routing(monkeypatch):
    monkeypatch.setattr(punctuation, "_load", lambda: lambda text: text + "!")
    auto = punctuation.make_punctuator({})
    assert auto("hi", DEFAULT_MODEL) == "hi"
    assert auto("hi", AED) == "hi!"
    forced = punctuation.make_punctuator({"backend": "firered"})
    assert forced("hi", DEFAULT_MODEL) == "hi!"
    assert forced(" ", DEFAULT_MODEL) == " "
    for backend in ("native", "off"):
        assert punctuation.make_punctuator({"backend": backend}) is None
    for config in (None, {"backend": []}, {"backend": "unknown"}, {"typo": True}):
        with pytest.raises(ValueError):
            punctuation.make_punctuator(config)


def test_only_firered_aed_uses_punctuation():
    calls = []
    restore = punctuation.FireRedPunc(loader=lambda: lambda s: calls.append(s) or s + "？")
    assert restore("你好吗", AED) == "你好吗？"
    assert restore("原文。", DEFAULT_MODEL) == "原文。"
    assert restore("hello", "other/asr") == "hello"
    assert restore("", AED) == ""
    assert calls == ["你好吗"]


def test_fallback_warns_once_without_losing_transcript(caplog):
    from mlx_asr_server.punctuation import FireRedPunc

    def offline():
        raise OSError("uncached weights")

    restore = FireRedPunc(loader=offline)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert restore("你好", AED) == "你好"
        assert restore("hello", AED) == "hello"
    assert caplog.text.count("FireRedPunc unavailable") == 1


def test_render_uses_original_offsets_not_reconstructed_words():
    from mlx_asr_server.punctuation import _render

    assert _render("你好吗", [(0, 1), (1, 2), (2, 3)], [0, 0, 3]) == "你好吗？"
    # Two subword pieces, an existing mark, then a word after two spaces.
    assert _render("OpenAI,  why", [(0, 4), (4, 6), (6, 7), (9, 12)],
                   [1, 1, 2, 3]) == "OpenAI,  why?"
    assert _render("你好 GPT6", [(0, 1), (1, 2), (3, 6), (6, 7)],
                   [0, 1, 2, 4]) == "你好， GPT6！"


def test_long_input_preserves_alignment_across_bert_windows():
    from mlx_asr_server.punctuation import _predict

    def infer(ids):
        assert len(ids) <= 511  # one additional position is reserved for CLS
        return list(ids)

    tokens = list(range(1357))
    assert list(_predict(tokens, infer)) == tokens
    assert list(_predict([], infer)) == []


def test_one_bad_input_does_not_disable_the_session(caplog):
    from mlx_asr_server.punctuation import FireRedPunc

    def infer(text):
        if text == "bad":
            raise ValueError("bad input")
        return text + "."

    restore = FireRedPunc(loader=lambda: infer)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert restore("bad", AED) == "bad"
    assert "FireRedPunc unavailable" in caplog.text
    assert restore("hello", AED) == "hello."
