"""Exercise routing without downloading model weights in CI."""

import warnings

from mlx_asr_server.transcribe import DEFAULT_MODEL

AED = "mlx-community/FireRedASR2-AED-mlx"


def test_only_firered_aed_uses_punctuation():
    from mlx_asr_server import punctuation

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
