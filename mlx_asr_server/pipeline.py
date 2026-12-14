"""Operator-owned routing and transcript stages; no client-supplied plugins or URLs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .transcribe import DEFAULT_MODEL


def load_config(path):
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8")) if path else {}
    if not isinstance(data, dict) or data.keys() - {"stt", "punctuation", "cleanup"}:
        raise ValueError("expected a JSON object with stt, punctuation and/or cleanup")
    if not all(isinstance(section, dict) for section in data.values()):
        raise ValueError("each configuration section must be an object")
    stt = data.get("stt", {})
    if stt.keys() - {"model", "language", "routes", "models"}:
        raise ValueError("unknown stt setting")
    Router(**stt)
    return data


def language_code(value: str) -> str:
    if not value or value == "auto":
        return ""
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{2,8})*", value):
        raise ValueError("language must be a language code, e.g. fr or fr-CA")
    return re.split("[-_]", value.lower())[0]


class Router:
    def __init__(self, model=DEFAULT_MODEL, routes=None, language="", models=()):
        if not isinstance(models, (list, tuple)) or not isinstance(routes, (dict, type(None))):
            raise ValueError("stt.models must be an array and stt.routes an object")  # noqa: TRY004
        ids = [model, *(routes or {}).values(), *models]
        if any(not isinstance(m, str) or not m.strip() or m != m.strip() or m == "auto" for m in ids):
            raise ValueError("expected nonempty model IDs other than auto")
        if not isinstance(language, str):
            raise ValueError("expected stt.language string")  # noqa: TRY004
        self.model = model
        self.language = language_code(language)
        self.routes = {language_code(k): v for k, v in (routes or {}).items()}
        if "" in self.routes or len(self.routes) != len(routes or {}):
            raise ValueError("each route must use a distinct base language")
        self.models = list(dict.fromkeys(ids))

    def select(self, requested, language):
        lang = language_code(language) if language else self.language
        if not requested or requested == "auto":
            return self.routes.get(lang, self.model), lang
        if requested not in self.models:
            raise ValueError("unconfigured model; see /v1/models or use auto")
        return requested, lang
