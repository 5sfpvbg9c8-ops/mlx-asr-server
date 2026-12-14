# mlx-asr-server

An OpenAI-compatible speech-to-text HTTP server that runs entirely on your Mac.
No API key, no audio leaving the machine, no per-minute cost: `POST
/v1/audio/transcriptions` with `multipart/form-data`, get `{"text": "..."}` back.

Point any client that speaks the OpenAI audio API at `http://127.0.0.1:11437/v1`
and it works — that includes the `openai` Python/Node SDKs, dictation apps with a
"custom OpenAI endpoint" field, and shell `curl`.

```console
$ curl -s -X POST http://127.0.0.1:11437/v1/audio/transcriptions \
       -F file=@clip.m4a
{"text": "所以我们下一步先看工具链。"}
```

## Why this exists

Apple Silicon is fast enough to run a decent ASR model locally, and `mlx-audio`
already ships the models. What was missing is the boring part: a stable HTTP
surface that existing tools can talk to, and post-processing that turns raw model
output into text you can actually type.

Both are small, unglamorous problems that every local-dictation setup hits:

* **Formats.** A recorder sends 48 kHz stereo `m4a`, an iOS app sends `webm`, a
  script sends 16 kHz mono `wav`. The server resamples everything to 16 kHz mono
  through ffmpeg and never asks the client to care.
* **Digits.** Mandarin models happily answer `用GPT六个` when you said "用 GPT6".
  Naively converting every Chinese numeral destroys normal prose (`三个` → `3个`),
  so conversion only happens next to a Latin token.
* **Hallucination.** On silence or noise these models emit Devanagari, Arabic, or
  eighty copies of `う` in a row. Dictation software should drop that, not paste
  it into your editor.

## Install

Requires macOS on Apple Silicon, Python ≥ 3.10, and `ffmpeg` (`brew install ffmpeg`).

```console
git clone https://github.com/5sfpvbg9c8-ops/mlx-asr-server
cd mlx-asr-server
python -m venv .venv && source .venv/bin/activate
pip install -e '.[mlx]'        # mlx + mlx-audio, the model runtime
```

The model weights are pulled from Hugging Face on first run (`~1 GB` for
Fun-ASR-Nano) and cached. After that the server works offline.

## Run

```console
mlx-asr-server                                  # 127.0.0.1:11437
mlx-asr-server --port 9000 --host 0.0.0.0       # LAN access (no auth — see Limits)
mlx-asr-server --hotwords ./hotwords.txt        # names, product names, jargon
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

`--hotwords` takes one term per line and is passed straight to the model, which
measurably improves recall on proper nouns.

### Endpoints

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | OpenAI wire format: `file`, optional `model`, `language`, `prompt` |
| `POST` | `/v1/chat/completions` | client compat: `data:audio/...;base64` inside a message, returns a chat completion |
| `GET` | `/v1/models` | the configured model id |
| `GET` | `/health` | liveness |

Raw audio bodies (`Content-Type: audio/wav`), JSON with base64 audio, and chunked
transfer encodings are all accepted, because real clients send all of them.

### Use from the OpenAI SDK

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:11437/v1", api_key="not-needed")
print(client.audio.transcriptions.create(
    model="mlx-community/Fun-ASR-Nano-2512", file=open("clip.m4a", "rb")).text)
```

## Measured performance

M4 Mac mini, 24 GB, `mlx-community/Fun-ASR-Nano-2512`, model already resident:

| Audio | Latency |
|---|---|
| 1.5 s clip (m4a, needed ffmpeg resampling) | 0.43 s |
| 7.6 s clip (16 kHz wav) | 0.59 s |
| model cold load | 2.3 s |

Roughly 12x faster than real time, which is what makes push-to-talk feel instant.

Any `mlx-audio` STT checkpoint that returns `text` works — the request path is
model-agnostic. Verified here with `mlx-community/Fun-ASR-Nano-2512` (Chinese,
punctuation and casing included) and `mlx-community/FireRedASR2-AED-mlx`
(raw output has no punctuation). `--model` sets the default; a request can
select another checkpoint with `model`.

### FireRedASR2-AED punctuation

With `pip install -e '.[mlx]'`, run:

```console
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

The first nonempty FireRedASR2-AED transcript loads
[FireRedPunc](https://huggingface.co/FireRedTeam/FireRedPunc) locally using a
[pinned ONNX export](https://huggingface.co/jiangzhuo9357/fireredpunc-onnx/tree/21ae0448b33874552d0c69dfcb0f1db45edf3f79)
(Apache-2.0, about 163 MB). The model runs on CPU, not a remote service.
The weights are cached by Hugging Face, not bundled here. For offline use,
transcribe a short sample once before setting `HF_HUB_OFFLINE=1`.

* The request's effective model name must end in the path component
  `FireRedASR2-AED-mlx` or `FireRedASR2-AED` (case insensitive).
  Fun-ASR-Nano keeps its own punctuation and never loads FireRedPunc.
* The restorer inserts Chinese marks for text containing Chinese characters,
  ASCII marks otherwise. It preserves spelling, spacing and letter case.
  Example: `你好今天天气怎么样我们一起去公园吧` → `你好，今天天气怎么样？我们一起去公园吧。`.
* `--no-punc` skips FireRedPunc. `--no-postprocess` skips all post-processing.
  If loading fails, the server warns and continues without restoration until
  restarted. If only one prediction fails, the ASR text is kept for that request.

## Design notes

* **No web framework.** Four routes on `http.server`, so the only dependency is
  the model runtime. This runs next to a desktop app that ships its own Python;
  adding FastAPI + uvicorn to a dictation path buys nothing.
* **Post-processing is separable.** Set `--no-postprocess` to get raw model
  output. `normalize.py` is pure functions and unit-tested without weights.
* **Model access is injected.** The HTTP layer takes a `transcribe_fn`, which is
  why `tests/test_http.py` exercises the full request path in 0.3 s with a stub
  instead of downloading a gigabyte in CI.

## Limits

* Apple Silicon only (MLX). On Intel Macs or Linux, use `whisper.cpp` instead.
* **No authentication.** It binds to `127.0.0.1` by default; if you expose it on
  a LAN, put it behind a reverse proxy or Tailscale.
* No streaming/partial transcripts. One request, one finished transcript.
* Inference is serialized behind a lock: threaded accept, one decode at a time.
  MLX decode is not reentrant, and queuing is invisible for dictation. For batch
  work call the library directly and parallelize across processes.

## Tests

```console
pip install -e '.[dev]'
pytest -q          # no model weights required
```

## 中文说明

这个项目把本机的 MLX 语音识别模型包成一个 OpenAI 兼容的 HTTP 服务，任何支持
`/v1/audio/transcriptions` 的客户端（OpenAI SDK、各类听写 App 的"自定义接口"）都能直接连，
完全本地、离线、零调用成本。额外处理了两件本地听写一定会遇到的问题：中英混说时的数字
还原（`GPT六个` → `GPT6`，但不动 `三个人` 这种正常表达），以及模型在噪声上吐出的
幻觉文本（印地语/阿拉伯语字符、单字无限重复）直接丢弃。仅支持 Apple Silicon。

选择 FireRedASR2-AED 时自动用 FireRedPunc 补中英文标点。首次识别出非空文本时
会下载约 163 MB 的标点模型，之后可离线使用。`--no-punc` 仅关闭补标点，
`--no-postprocess` 关闭全部后处理。默认的 Fun-ASR-Nano 不加载标点模型。

## License

MIT
