from mlx_asr_server.normalize import normalize_numbers, sanitize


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
