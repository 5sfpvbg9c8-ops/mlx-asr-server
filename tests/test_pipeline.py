import json

import pytest


def test_routes_language_and_explicit_model(tmp_path):
    from mlx_asr_server.pipeline import Router, load_config

    path = tmp_path / "server.json"
    path.write_text(json.dumps({"stt": {"model": "local", "routes": {"fr": "parakeet"}}}))
    config = load_config(path)
    router = Router(**config["stt"])
    assert router.select("", "FR-ca") == ("parakeet", "fr")
    assert router.select("auto", "fr") == ("parakeet", "fr")
    assert router.select("local", "fr") == ("local", "fr")
    assert router.select("", "") == ("local", "")
    assert router.select("", "en") == ("local", "en")
    with pytest.raises(ValueError):
        router.select("", "bad input")
    with pytest.raises(ValueError):
        router.select("unconfigured", "fr")


@pytest.mark.parametrize("data", [[], {"typo": {}}, {"stt": {"model": "auto"}},
                                  {"stt": {"routes": {"en": 1}}},
                                  {"stt": {"models": "abc"}}, {"cleanup": None},
                                  {"stt": {"modle": "foo"}}])
def test_invalid_config_rejected(tmp_path, data):
    from mlx_asr_server.pipeline import load_config

    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_config(path)


def test_http_routing_and_model_policy():
    import threading
    import urllib.error
    import urllib.request

    from mlx_asr_server.http_server import make_server
    from mlx_asr_server.pipeline import Router

    router = Router(model="base", routes={"ru": "euro"}, models=["extra"])
    seen = []

    def decode(path, model, language):
        seen.append((model, language))
        return "Добрый день!"

    with make_server("127.0.0.1", 0, model_id="base", router=router,
                     prepare_fn=lambda _: "clip", transcribe_fn=decode) as srv:
        url = f"http://127.0.0.1:{srv.server_port}/v1/"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(url + "models", timeout=5) as res:
                assert [m["id"] for m in json.load(res)["data"]] == ["base", "euro", "extra"]
            for model in ("auto", "extra", "not-authorized"):
                body = json.dumps({"language": "ru-RU", "model": model, "audio": "YQ==",
                                   "cleanup": {"backend": "off"}}).encode()
                req = urllib.request.Request(url + "audio/transcriptions", data=body,
                                             headers={"Content-Type": "application/json"})
                if model == "not-authorized":
                    with pytest.raises(urllib.error.HTTPError) as exc:
                        urllib.request.urlopen(req, timeout=5)
                    assert exc.value.code == 400
                    exc.value.close()
                else:
                    with urllib.request.urlopen(req, timeout=5) as res:
                        assert json.load(res)["text"] == "Добрый день!"
        finally:
            srv.shutdown()
            thread.join(5)
    assert seen == [("euro", "ru"), ("extra", "ru")]


def test_cli_config_and_disabling_stages(monkeypatch, tmp_path):
    from mlx_asr_server import cli

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"stt": {"model": "custom", "routes": {"es": "euro"}},
                                "punctuation": {"backend": "native"},
                                "cleanup": {"backend": "off"}}))
    seen = {}

    class FakeServer:
        server_port = 0

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return FakeServer()

    monkeypatch.setattr(cli, "make_server", capture)
    assert cli.main(["--config", str(path), "--no-preload", "--workdir", str(tmp_path),
                     "--model", "override", "--language", "es"]) == 0
    assert seen["router"].select("", "") == ("euro", "es")
    assert seen["model_id"] == "override"
    assert not seen["rules"] and not seen["punctuation"] and not seen["cleanup"]
