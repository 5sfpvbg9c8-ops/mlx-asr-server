"""The HTTP surface: OpenAI-compatible transcription plus a health endpoint.

Implemented on http.server, so the server has no dependencies beyond the model
runtime itself. That is deliberate: this runs next to a desktop app that already
ships its own Python, and pip-installing FastAPI/uvicorn into a dictation
pipeline is a poor trade for four routes.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .normalize import process_text
from .punctuation import FireRedPunc

_DATA_URL = re.compile(r"data:audio/[A-Za-z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)")


def parse_multipart(body: bytes, boundary: bytes) -> tuple[dict, dict]:
    """Minimal multipart/form-data parser.

    Only one trailing CRLF belongs to the delimiter. Stripping all trailing CR/LF
    bytes corrupts binary audio that happens to end in 0x0a or 0x0d.
    """
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}
    sep = b"--" + boundary
    for part in body.split(sep):
        part = part.lstrip(b"\r\n")
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]
        header = head.decode("utf-8", "ignore")
        m = re.search(r'name="([^"]+)"(?:;\s*filename="([^"]*)")?', header)
        if not m:
            continue
        name, filename = m.group(1), m.group(2)
        if filename is not None:
            files[name] = data
        else:
            fields[name] = data.decode("utf-8", "ignore").strip()
    return fields, files


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # injected by make_server()
    transcribe_fn = None          # (audio_path, model_id) -> str
    prepare_fn = None             # (bytes) -> path
    model_id = ""
    log_fn = None
    postprocess = True
    punctuate = None
    router = None
    cleanup = None
    rules = True

    def _json(self, code: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = self.path.rstrip("/")
        if path in ("/v1/models", "/models"):
            self._json(200, {"object": "list",
                             "data": [{"id": mid, "object": "model", "owned_by": "mlx-asr-server"}
                                      for mid in (self.router.models if self.router else [self.model_id])]})
        elif path in ("", "/health"):
            self._json(200, {"status": "ok", "model": self.model_id})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def _read_body(self) -> bytes:
        encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in encoding:                    # some clients omit Content-Length
            chunks = []
            while True:
                line = self.rfile.readline().strip()
                try:
                    size = int(line.split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(chunks)
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _extract_audio(self, raw: bytes, content_type: str) -> tuple[bytes | None, dict]:
        fields: dict[str, str] = {}
        if "multipart/form-data" in content_type:
            boundary = content_type.split("boundary=")[-1].strip().strip('"').encode()
            fields, files = parse_multipart(raw, boundary)
            return next(iter(files.values()), None), fields
        if raw[:4] == b"RIFF" or content_type.startswith("audio/"):
            return raw, fields                       # raw audio body
        try:
            payload = json.loads(raw.decode("utf-8", "ignore") or "{}")
        except ValueError:
            payload = {}
        for key in ("model", "language", "prompt"):
            if payload.get(key):
                fields[key] = str(payload[key])
        m = _DATA_URL.search(raw.decode("utf-8", "ignore"))
        if m:
            return base64.b64decode(re.sub(r"\s+", "", m.group(1))), fields
        for key in ("file", "audio", "data", "audio_base64"):
            if payload.get(key):
                return base64.b64decode(str(payload[key]).split(",")[-1]), fields
        return None, fields

    def do_POST(self) -> None:
        t0 = time.time()
        raw = self._read_body()
        is_chat = self.path.startswith(("/v1/chat", "/chat"))
        audio, fields = self._extract_audio(raw, self.headers.get("Content-Type") or "")
        if not audio:
            self.log_fn({"evt": "no_audio", "path": self.path, "bytes": len(raw)})
            self._json(400, {"error": {"message": "no audio in request"}})
            return

        model = fields.get("model") or ""
        language = fields.get("language") or ""
        if self.router:
            try:
                model, language = self.router.select(model, language)
            except ValueError as exc:
                self._json(400, {"error": {"message": str(exc)}})
                return
        effective = model or self.model_id
        try:
            # The audio preparer reuses scratch filenames: lock both steps together.
            with self.decode_lock:
                path = self.prepare_fn(audio)
                text = (self.transcribe_fn(path, model, language) if self.router
                        else self.transcribe_fn(path, model))
            err = None
        except Exception as exc:                              # noqa: BLE001
            text, err = "", f"{type(exc).__name__}: {exc}"
        raw_text = text
        if text and self.postprocess:
            if self.rules:
                text = process_text(text, language, effective)
            if text and self.punctuate is not None:
                text = self.punctuate(text, effective)
            if text and self.cleanup is not None:
                text = self.cleanup(text, language)
        self.log_fn({"evt": "transcribe", "path": self.path, "bytes": len(audio),
                     "model": effective, "language": language,
                     "raw": raw_text, "text": text, "err": err,
                     "ms": int((time.time() - t0) * 1000)})
        if err:
            self._json(500, {"error": {"message": err}})
            return
        if is_chat:
            self._json(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex[:12],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": effective,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
        else:
            self._json(200, {"text": text})

    def log_message(self, fmt: str, *args) -> None:
        if self.log_fn:
            self.log_fn({"evt": "http", "msg": fmt % args})


def make_server(host: str, port: int, *, transcribe_fn, prepare_fn,
                model_id: str, log_fn=None, postprocess: bool = True,
                punctuation=True, router=None, cleanup=None, rules=True) -> ThreadingHTTPServer:
    if punctuation is True:
        punctuation = FireRedPunc() if postprocess else None
    handler = type("BoundHandler", (Handler,), {
        "transcribe_fn": staticmethod(transcribe_fn),
        "prepare_fn": staticmethod(prepare_fn),
        "model_id": model_id,
        "log_fn": staticmethod(log_fn or (lambda obj: None)),
        "postprocess": postprocess,
        "router": router,
        "decode_lock": threading.Lock(),
        "rules": rules,
        "cleanup": staticmethod(cleanup) if cleanup else None,
        "punctuate": staticmethod(punctuation) if punctuation else None,
    })
    return ThreadingHTTPServer((host, port), handler)
