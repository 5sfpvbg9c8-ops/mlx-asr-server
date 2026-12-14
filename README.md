# mlx-asr-server

**English** · [简体中文](README.zh-CN.md) · [Français](README.fr.md) · [Español](README.es.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

Transcribe audio on an Apple Silicon Mac through an OpenAI-compatible HTTP endpoint. Use the same dictation client and choose a speech model, punctuation engine and text cleanup method independently. The default pipeline needs no API key and sends neither audio nor text to a cloud service.

## Quick start

Install Python 3.10 or later and FFmpeg. Run these commands in Terminal:

```sh
brew install ffmpeg
git clone https://github.com/5sfpvbg9c8-ops/mlx-asr-server.git
cd mlx-asr-server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx]'
mlx-asr-server --config examples/multilingual.json
```

In another terminal, replace `clip.wav` with your file and `fr` with the spoken language:

```sh
curl -s http://127.0.0.1:11437/v1/audio/transcriptions \
  -F file=@clip.wav -F language=fr -F model=auto
```

The response is JSON with a `text` field. For example, our French test returned:

```json
{"text":"Bonjour, il fait beau ce matin, allons au marché."}
```

## Choosing a language and a model

The [multilingual configuration](examples/multilingual.json) routes requests by the language code you supply. These are the routes tested with short synthetic speech samples, not accuracy benchmarks.

| Language | Code | Speech model |
|---|---|---|
| Chinese | `zh` | Fun-ASR-Nano |
| English | `en` | Parakeet v3 |
| French | `fr` | Parakeet v3 |
| Spanish | `es` | Parakeet v3 |
| Russian | `ru` | Parakeet v3 |
| Arabic | `ar` | Qwen3-ASR |

* Set `model=auto` or omit the model to use the language route. Regional tags like `fr-CA` use the base language. The router does not listen to the audio to guess its language. Without a matching route it uses the default model.
* Set `model` to a configured ID to override routing. Check `GET /v1/models` for allowed IDs. Add extra checkpoints to `stt.models`. Requests for other IDs return HTTP 400 instead of downloading arbitrary weights.
* Without a configuration file, the default is `mlx-community/Fun-ASR-Nano-2512`. Use `--model` to set the default and `--language` to supply a missing language hint. Model support for hints and `--hotwords` (one term per line) varies.

## Configure the three stages

Copy the example JSON and start the server with `--config your-file.json`. Change one section at a time. Only the server operator can set plugins and service URLs.

### 1. Speech recognition

Use an `mlx-audio` compatible checkpoint ID or local model directory in `stt.model`, `stt.routes` or `stt.models`. For example, to use FireRedASR2-AED without a routing file:

```sh
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

### 2. Punctuation

* `punctuation.backend` defaults to `auto`: keep native punctuation, except for FireRedASR2-AED, where [FireRedPunc](https://huggingface.co/FireRedTeam/FireRedPunc) runs locally on the CPU. The first nonempty result downloads a [pinned ONNX export](https://huggingface.co/jiangzhuo9357/fireredpunc-onnx/tree/21ae0448b33874552d0c69dfcb0f1db45edf3f79) of about 163 MB. Punctuation is predicted and can be wrong.
* `native`, `off` or `--no-punc` skips extra punctuation. `firered` forces it for all models. For a local bundle, point `punctuation.model` to a directory containing `tokenizer.json` and `punc.q8w.onnx`.
* For a different engine, use `custom` and set `punctuation.callable` to an installed `module:function`. It runs as `fn(text, model_id, **options)` and must return a string. Supply settings in `punctuation.options`. Load only trusted code: plugins run inside the server process.

### 3. Transcript cleanup

The default `cleanup.backend` is `rules`. It removes punctuation-only output, reduces long repetitions and normalizes some Chinese numerals next to Latin text. It preserves Arabic and Cyrillic. Use `off` to skip cleanup or `--no-postprocess` to bypass both punctuation and cleanup.

To edit text with a local Ollama model, replace the `cleanup` section with the object below. Use a model installed on your Mac. The `prompt` adds instructions to the built-in editing prompt.

```json
{
  "backend": "ollama",
  "model": "gemma3:12b",
  "base_url": "http://127.0.0.1:11434",
  "timeout": 60,
  "prompt": "Preserve names, numbers and the original language."
}
```

For an OpenAI-compatible chat server, use `backend` = `openai` and a `base_url` ending in `/v1`. If needed, set `api_key_env` to the name of an environment variable, never the key itself. Non-loopback destinations require HTTPS and `allow_remote` set to `true`. This sends transcript text to that service and may incur charges. Model edits can change meaning. On timeout or failure, the server keeps the text from before the edit.

## Client integration

Install `openai` separately to use the Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11437/v1", api_key="not-needed")
with open("clip.wav", "rb") as audio:
    result = client.audio.transcriptions.create(model="auto", file=audio, language="fr")
print(result.text)
```

`POST /v1/audio/transcriptions` accepts multipart uploads, raw audio or JSON with base64 audio. FFmpeg converts audio to 16 kHz mono when possible. `POST /v1/chat/completions` accepts embedded audio data URLs for transcription only. `GET /health` reports server status and the default model, not whether all weights have loaded.

## Offline use and privacy

* Weights are not bundled. Hugging Face downloads them on first use. Transcribe a sample with each model you need before setting `HF_HUB_OFFLINE=1`. Only the current speech model stays resident. Switching checkpoints reloads weights from disk. Use `--no-preload` to defer the default model.
* Keep the server on `127.0.0.1`. There is no authentication. Audio and transcript files can remain under `--workdir` (default `~/.cache/mlx-asr-server`). Optional `--log-dir` logs raw and processed transcripts. Protect those directories.
* Requests return one final transcript, not a stream. Audio preparation and recognition run one request at a time.

## Tests and license

The automated tests run without model weights:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

The server uses the [MIT license](LICENSE). Model weights have their own licenses.