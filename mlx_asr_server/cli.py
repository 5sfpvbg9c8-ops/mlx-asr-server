"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

from . import __version__
from .audio import to_wav16k
from .cleanup import Cleanup
from .http_server import make_server
from .pipeline import Router, load_config
from .punctuation import make_punctuator
from .transcribe import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, ModelRegistry


def _logger(log_dir: str):
    if not log_dir:
        return lambda obj: None
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "requests.jsonl")
    lock = threading.Lock()

    def write(obj: dict) -> None:
        obj = {"t": time.strftime("%F %T"), **obj}
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return write


def _read_hotwords(path: str | None) -> list[str] | None:
    if not path:
        return None
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            words = [w.strip() for w in f if w.strip()]
        return words or None
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="mlx-asr-server",
        description="OpenAI-compatible local speech-to-text server (Apple Silicon / MLX).",
    )
    p.add_argument("--host", default=os.environ.get("MLX_ASR_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("MLX_ASR_PORT", "11437")))
    p.add_argument("--config", default=os.environ.get("MLX_ASR_CONFIG"), help="pipeline JSON file")
    p.add_argument("--language", help="default language code (e.g. fr); auto clears the hint")
    p.add_argument("--model",
                   help=f"mlx-audio STT checkpoint (default: {DEFAULT_MODEL})")
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--hotwords", default=os.environ.get("MLX_ASR_HOTWORDS"),
                   help="file with one hotword per line (names, product names, jargon)")
    p.add_argument("--workdir", default=os.environ.get("MLX_ASR_WORKDIR", "~/.cache/mlx-asr-server"))
    p.add_argument("--log-dir", default=os.environ.get("MLX_ASR_LOG_DIR"),
                   help="append one JSON line per request to this directory")
    p.add_argument("--no-postprocess", action="store_true",
                   help="return raw ASR output (skip all post-processing)")
    p.add_argument("--no-punc", action="store_true",
                   help="disable automatic FireRedPunc for FireRedASR2-AED")
    p.add_argument("--no-preload", action="store_true",
                   help="do not load the model before the first request")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)

    try:
        config = load_config(args.config)
        stt = config.get("stt", {}).copy()
        stt["model"] = args.model or stt.get("model") or os.getenv("MLX_ASR_MODEL", DEFAULT_MODEL)
        if args.language is not None:
            stt["language"] = args.language
        router = Router(**stt)
        args.model = router.model
        punctuation = None
        cleanup = None
        rules = False
        if not args.no_postprocess:
            if not args.no_punc:
                punctuation = make_punctuator(config.get("punctuation", {}))
            settings = config.get("cleanup", {})
            backend = settings.get("backend", "rules")
            rules = backend != "off"
            if backend not in ("rules", "off"):
                cleanup = Cleanup(settings)
    except (OSError, ValueError, TypeError, ImportError, AttributeError) as exc:
        p.error(str(exc))

    workdir = os.path.expanduser(args.workdir)
    os.makedirs(workdir, exist_ok=True)
    log = _logger(os.path.expanduser(args.log_dir) if args.log_dir else "")
    registry = ModelRegistry(default_model=args.model,
                             system_prompt=args.system_prompt,
                             hotwords=_read_hotwords(args.hotwords),
                             workdir=workdir, log=log)

    def prepare(data):
        return to_wav16k(data, workdir)

    server = make_server(args.host, args.port,
                         transcribe_fn=registry.transcribe,
                         prepare_fn=prepare,
                         model_id=args.model,
                         log_fn=log,
                         postprocess=not args.no_postprocess,
                         punctuation=punctuation, router=router, cleanup=cleanup, rules=rules)

    if not args.no_preload:
        try:
            registry.warmup()
        except Exception as exc:                             # noqa: BLE001
            print(f"warning: preload failed ({exc}); will load on first request",
                  file=sys.stderr)

    print(f"mlx-asr-server {__version__} listening on http://{args.host}:{server.server_port}  model={args.model}",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
