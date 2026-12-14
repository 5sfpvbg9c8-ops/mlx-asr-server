import pytest

from mlx_asr_server import normalize
from mlx_asr_server.normalize import normalize_numbers, sanitize


@pytest.mark.parametrize("language,text", [
    ("ar", "مَرْحَبًا بالعالم ١٢٣"),
    ("zh", "三个人一起走。"),
    ("en", "The meeting starts at 10:30."),
    ("fr", "À Noël, 1 000 000,50 €."),
    ("ru", "Добрый день, мир!"),
    ("es", "¿Cuánto cuesta? 1.234,56 €"),
    ("fr", "Éàç"),
    ("", "你好 — Привет, مرحبا, café 00000012"),
])
def test_process_text_preserves_multilingual_speech(language, text):
    assert normalize.process_text(text) == text
    assert normalize.process_text(text, language=language, model_id="firered") == text


@pytest.mark.parametrize("text,expected", [
    ("  ؟،…！ ", ""),
    ("う" * 80, "う"),
    ("  Привет!!!!!!  ", "Привет!"),
    ("1000000 ١١١١١١ 000000", "1000000 ١١١١١١ 000000"),
])
def test_process_text_filters_noise_not_numbers(text, expected):
    assert normalize.process_text(text) == expected


@pytest.mark.parametrize("language,text,expected", [
    ("zh-CN", "用GPT六写的", "用GPT6写的"),
    ("zh", "API 三点零", "API 3.0"),
    ("fr", "Version API 三点零", "Version API 三点零"),
    ("es", "Modelo X二零", "Modelo X二零"),
    ("", "Version API 三点零", "Version API 三点零"),
    ("zh", "三个人一起走", "三个人一起走"),
])
def test_process_text_limits_chinese_numbers_to_chinese(language, text, expected):
    assert normalize.process_text(text, language) == expected


def test_digits_after_latin():
    assert normalize_numbers("用GPT六写的") == "用GPT6写的"
    assert normalize_numbers("X二零型号") == "X20型号"
    assert normalize_numbers("API 三点零") == "API 3.0"


def test_prose_numbers_untouched():
    assert normalize_numbers("三个人一起走") == "三个人一起走"
    assert normalize_numbers("我们先聊十分钟") == "我们先聊十分钟"
    assert normalize_numbers("百度一下") == "百度一下"
    assert normalize_numbers("数字一百二十三万") == "数字一百二十三万"


def test_long_runs_untouched():
    assert normalize_numbers("GPT 一二百三十四") == "GPT 一二百三十四"


def test_sanitize_drops_hallucinated_scripts():
    assert sanitize("\u0928\u092e\u0938\u094d\u0924\u0947") == ""      # Devanagari
    assert sanitize("\u0645\u0631\u062d\u0628\u0627") == ""              # Arabic
    assert sanitize("") == ""
    assert sanitize("。。。") == ""


def test_sanitize_collapses_repeats():
    assert sanitize("\u3046" * 80) == "\u3046"


def test_sanitize_keeps_real_text():
    assert sanitize("我们今天先看工具链。") == "我们今天先看工具链。"
