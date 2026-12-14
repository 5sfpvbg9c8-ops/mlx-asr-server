"""End-to-end HTTP test with a stubbed model, so it runs without weights."""

import json
import threading
import urllib.request

import pytest

from mlx_asr_server.http_server import make_server

BOUNDARY = "----testboundary"


def _multipart(audio: bytes, model: str = "") -> bytes:
    out = b""
    if model:
        out += (f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                f"{model}\r\n").encode()
    out += (f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
    out += audio + b"\r\n"
    out += f"--{BOUNDARY}--\r\n".encode()
    return out


@pytest.fixture()
def server():
    seen = {}

    def transcribe(path, model_id):
        seen["path"] = path
        seen["model"] = model_id
        return "用GPT六写的"

    srv = make_server("127.0.0.1", 0,
                      transcribe_fn=transcribe,
                      prepare_fn=lambda data: "/dev/null",
                      model_id="stub-model")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, seen
    srv.shutdown()
    srv.server_close()


def _url(srv, path):
    return f"http://127.0.0.1:{srv.server_address[1]}{path}"


def test_health(server):
    srv, _ = server
    with urllib.request.urlopen(_url(srv, "/health"), timeout=5) as r:
        assert json.loads(r.read())["status"] == "ok"


def test_models(server):
    srv, _ = server
    with urllib.request.urlopen(_url(srv, "/v1/models"), timeout=5) as r:
        assert json.loads(r.read())["data"][0]["id"] == "stub-model"


def test_transcription(server):
    srv, seen = server
    req = urllib.request.Request(
        _url(srv, "/v1/audio/transcriptions"),
        data=_multipart(b"RIFF....WAVE", model="my-model"),
        headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        body = json.loads(r.read())
    assert body["text"] == "用GPT6写的"       # post-processing applied
    assert seen["model"] == "my-model"


def test_raw_audio_body(server):
    srv, _ = server
    req = urllib.request.Request(_url(srv, "/v1/audio/transcriptions"),
                                 data=b"RIFF....WAVE",
                                 headers={"Content-Type": "audio/wav"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert json.loads(r.read())["text"] == "用GPT6写的"


def test_no_audio_is_400(server):
    srv, _ = server
    req = urllib.request.Request(_url(srv, "/v1/audio/transcriptions"),
                                 data=b"{}", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400


AED = "mlx-community/FireRedASR2-AED-mlx"
NANO = "mlx-community/Fun-ASR-Nano-2512"


@pytest.mark.parametrize("default,requested,postprocess,punctuation,expected", [
    (AED, "", True, True, "你好吗？"),
    (AED, NANO, True, True, "你好吗"),
    (NANO, AED, True, True, "你好吗？"),
    (AED, "", False, True, "你好吗"),
    (AED, "", True, False, "你好吗"),
])
def test_punctuation_routes_by_effective_model(monkeypatch, default, requested,
                                               postprocess, punctuation, expected):
    from mlx_asr_server import punctuation as punc

    monkeypatch.setattr(punc, "_load", lambda: lambda text: text + "？")
    logs = []
    srv = make_server("127.0.0.1", 0, transcribe_fn=lambda *_: "你好吗",
                      prepare_fn=lambda _: "unused", log_fn=logs.append,
                      model_id=default,
                      postprocess=postprocess, punctuation=punctuation)
    with srv:
        thread = threading.Thread(target=srv.handle_request, daemon=True)
        thread.start()
        req = urllib.request.Request(
            _url(srv, "/v1/audio/transcriptions"),
            data=_multipart(b"RIFF....WAVE", model=requested),
            headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            assert json.load(response)["text"] == expected
        thread.join(5)
    event = next(row for row in logs if row["evt"] == "transcribe")
    assert event["raw"] == "你好吗"
    assert event["text"] == expected
