"""Text post-processing that ASR models get wrong out of the box.

Two independent problems, both seen with real Mandarin/English mixed dictation:

1. Digits. Models emit Chinese numerals inside Latin contexts ("GPT六个" for
   "GPT6", "X二零" for "X20"). Converting every Chinese numeral would wreck
   ordinary prose ("三个" -> "3个"), so we only convert runs that are adjacent
   to a Latin letter or digit.
2. Noise. process_text removes punctuation-only output and collapses repeated
   nonnumeric characters without rejecting any script. Chinese hints or untagged
   Chinese prose enable numeral conversion. sanitize retains its legacy zh/en filter.
"""

from __future__ import annotations

import re

_CN_DIGITS = dict(zip("零一二三四五六七八九", "0123456789"))
_CN_DIGITS["\u5e7a"] = "1"  # 幺 = 1, only ever appears as a spoken digit

_RUN = re.compile(r"[零一二三四五六七八九十百千幺]+")
_DECIMAL = re.compile(r"[零一二三四五六七八九]+(?:点[零一二三四五六七八九]+)+")
_LATIN = re.compile(r"[A-Za-z0-9]")


def _cn_run_to_int(run: str) -> str:
    """Convert a Chinese numeral run to ASCII digits; return input unchanged if unparsable."""
    if not run:
        return run
    if all(c in _CN_DIGITS for c in run):
        return "".join(_CN_DIGITS[c] for c in run)
    total = 0
    cur = 0
    for c in run:
        if c in _CN_DIGITS:
            cur = int(_CN_DIGITS[c])
        elif c == "\u5341":
            total += (cur or 1) * 10
            cur = 0
        elif c == "\u767e":
            total += (cur or 1) * 100
            cur = 0
        elif c == "\u5343":
            total += (cur or 1) * 1000
            cur = 0
        else:
            return run
    return str(total + cur)


def normalize_numbers(text: str, max_run: int = 3) -> str:
    """Turn Chinese numerals into ASCII digits only where a Latin context demands it.

    >>> normalize_numbers("用GPT六写的")
    '用GPT6写的'
    >>> normalize_numbers("三个人一起走")   # untouched prose
    '三个人一起走'
    """
    def _latin_adjacent(text: str, start: int, end: int) -> bool:
        """True when the numeral is glued to a Latin token on either side.

        Whitespace is skipped but only whitespace: "API 三点零" counts as Latin
        context, while "第3个人的三点建议" does not (the character before the
        run is 的, not the digit).
        """
        left = text[:start].rstrip()[-1:]
        right = text[end:].lstrip()[:1]
        return bool(_LATIN.match(left or " ") or _LATIN.match(right or " "))

    def decimal(m: re.Match) -> str:
        if not _latin_adjacent(text, *m.span()):
            return m.group(0)                 # "三点零" in prose stays as is
        return "".join(_CN_DIGITS.get(c, ".") for c in m.group(0))

    text = _DECIMAL.sub(decimal, text)

    def repl(m: re.Match) -> str:
        s, e = m.span()
        run = m.group(0)
        if e - s > max_run:          # long runs are prose counting, not identifiers
            return run
        if not _latin_adjacent(text, s, e) and not ("\u5e7a" in run and len(run) >= 2):
            return run                # keep prose: "百度" must not become "100度"
        if len(run) == 1 or all(c in "零一二三四五六七八九幺" for c in run):
            return _cn_run_to_int(run)
        return run

    return _RUN.sub(repl, text)


# Legacy exclusions for sanitize only; not appropriate for multilingual ASR.
_FOREIGN = re.compile(
    "[\u0900-\u097F"   # Devanagari
    "\u0600-\u06FF"    # Arabic
    "\u0400-\u04FF"    # Cyrillic
    "\uAC00-\uD7AF"    # Hangul
    "\u0E00-\u0E7F"    # Thai
    "\u10A0-\u10FF]"   # Georgian
)
_REPEAT = re.compile(r"(.)\1{5,}")
# CJK ideographs, kana (Japanese dictation is a supported use), Latin, digits.
_MEANINGFUL = re.compile(r"[\u3040-\u30ff\u4e00-\u9fffA-Za-z0-9]")
_PUNCT_ONLY = re.compile(r"^[\s。，、！？…~\-.,!?]*$")


def sanitize(text: str) -> str:
    """Drop hallucinated output; return "" when nothing usable is left.

    >>> sanitize("うううううううう")
    'う'
    >>> sanitize("नमस्ते")
    ''
    """
    if not text:
        return ""
    t = _FOREIGN.sub("", text).strip()
    t = _REPEAT.sub(r"\1", t)      # 80 x "う" in a row has been observed on white noise
    if not _MEANINGFUL.search(t):
        return ""
    if _PUNCT_ONLY.match(t):
        return ""
    return t


def process_text(text: str, language: str = '', model_id: str = '') -> str:
    """Clean multilingual transcripts without inferring a script from the model."""
    if not text or not any(char.isalnum() for char in text):
        return ""
    code = (language or "").lower().replace("_", "-").partition("-")[0]
    # Preserve legacy dictation behavior on untagged Chinese prose, but leave
    # foreign sentences with isolated Chinese numerals alone.
    chinese_prose = not code and any(
        "一" <= c <= "鿿" and c not in "零一二三四五六七八九十百千万亿两幺点" for c in text
    )
    if code in {"zh", "cmn", "chinese"} or chinese_prose:
        text = normalize_numbers(text)
    return _REPEAT.sub(lambda m: m[0] if m[1].isnumeric() else m[1], text.strip())
