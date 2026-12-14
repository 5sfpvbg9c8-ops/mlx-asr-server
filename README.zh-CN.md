# mlx-asr-server

[English](README.md) · **简体中文** · [Français](README.fr.md) · [Español](README.es.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

在 Apple Silicon Mac 上通过与 OpenAI 兼容的 HTTP 端点转录音频。使用同一个听写客户端，并可独立选择语音识别模型、标点恢复引擎和文本清理方法。默认流程无需 API 密钥，也不会向任何云服务发送音频或文本。

## 快速开始

安装 Python 3.10 或更高版本以及 FFmpeg。在终端中运行以下命令：

```sh
brew install ffmpeg
git clone https://github.com/5sfpvbg9c8-ops/mlx-asr-server.git
cd mlx-asr-server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx]'
mlx-asr-server --config examples/multilingual.json
```

在另一个终端中，将 `clip.wav` 替换为你的文件，将 `fr` 替换为音频所使用的语言：

```sh
curl -s http://127.0.0.1:11437/v1/audio/transcriptions \
  -F file=@clip.wav -F language=fr -F model=auto
```

响应为包含 `text` 字段的 JSON。例如，我们的法语测试返回：

```json
{"text":"Bonjour, il fait beau ce matin, allons au marché."}
```

## 选择语言和模型

[多语言配置](examples/multilingual.json) 会根据你提供的语言代码进行语言路由。以下路由已使用简短的合成语音样本测试，并非准确率基准测试。

| 语言 | 代码 | 语音识别模型 |
|---|---|---|
| 中文 | `zh` | Fun-ASR-Nano |
| 英语 | `en` | Parakeet v3 |
| 法语 | `fr` | Parakeet v3 |
| 西班牙语 | `es` | Parakeet v3 |
| 俄语 | `ru` | Parakeet v3 |
| 阿拉伯语 | `ar` | Qwen3-ASR |

* 设置 `model=auto` 或省略模型，即可使用语言路由。`fr-CA` 这类区域标签会使用其基础语言。路由器不会通过分析音频来推测语言。若没有匹配的路由，则使用默认模型。
* 将 `model` 设置为已配置的 ID 可覆盖语言路由。允许使用的 ID 请查看 `GET /v1/models`。额外的检查点请添加到 `stt.models`。请求其他 ID 时会返回 HTTP 400，而不会下载任意模型权重。
* 没有配置文件时，默认值为 `mlx-community/Fun-ASR-Nano-2512`。使用 `--model` 设置默认模型，使用 `--language` 补充缺失的语言提示。各模型对提示和 `--hotwords`（每行一个术语）的支持情况各不相同。

## 配置三个阶段

复制示例 JSON，并使用 `--config your-file.json` 启动服务器。每次只修改一个部分。只有服务器操作员可以设置插件和服务 URL。

### 1. 语音识别

在 `stt.model`、`stt.routes` 或 `stt.models` 中使用与 `mlx-audio` 兼容的检查点 ID 或本地模型目录。例如，在不使用路由文件的情况下使用 FireRedASR2-AED：

```sh
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

### 2. 标点恢复

* `punctuation.backend` 默认为 `auto`：保留模型原生标点，但 FireRedASR2-AED 除外，它使用 [FireRedPunc](https://huggingface.co/FireRedTeam/FireRedPunc) 在 CPU 上本地运行。首个非空结果会触发下载约 163 MB 的 [固定版本 ONNX 导出文件](https://huggingface.co/jiangzhuo9357/fireredpunc-onnx/tree/21ae0448b33874552d0c69dfcb0f1db45edf3f79)。标点是预测得出的，可能有误。
* `native`、`off` 或 `--no-punc` 会跳过额外的标点恢复。`firered` 会对所有模型强制启用标点恢复。对于本地包，请将 `punctuation.model` 指向包含 `tokenizer.json` 和 `punc.q8w.onnx` 的目录。
* 若使用其他引擎，请使用 `custom`，并将 `punctuation.callable` 设置为已安装的 `module:function`。它以 `fn(text, model_id, **options)` 形式运行，且必须返回字符串。请在 `punctuation.options` 中提供设置。只加载可信代码：插件在服务器进程内运行。

### 3. 文本清理

默认的 `cleanup.backend` 为 `rules`。它会移除仅含标点的输出，减少长段重复，并规范化与拉丁文字相邻的部分中文数字。它会保留阿拉伯文和西里尔文。使用 `off` 可跳过文本清理，使用 `--no-postprocess` 可同时绕过标点恢复和文本清理。

要使用本地 Ollama 模型编辑文本，请将 `cleanup` 部分替换为下面的对象。请使用已安装在你的 Mac 上的模型。`prompt` 会向内置编辑提示词追加指令。

```json
{
  "backend": "ollama",
  "model": "gemma3:12b",
  "base_url": "http://127.0.0.1:11434",
  "timeout": 60,
  "prompt": "Preserve names, numbers and the original language."
}
```

对于与 OpenAI 兼容的聊天服务器，请使用 `backend` = `openai`，并让 `base_url` 以 `/v1` 结尾。如有需要，将 `api_key_env` 设置为环境变量的名称，切勿填写密钥本身。非环回地址的目标必须使用 HTTPS，并将 `allow_remote` 设置为 `true`。这会把转录文本发送到该服务，并可能产生费用。模型编辑可能改变原意。超时或失败时，服务器会保留编辑前的文本。

## 客户端集成

单独安装 `openai` 以使用 Python SDK：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11437/v1", api_key="not-needed")
with open("clip.wav", "rb") as audio:
    result = client.audio.transcriptions.create(model="auto", file=audio, language="fr")
print(result.text)
```

`POST /v1/audio/transcriptions` 接受 multipart 上传、原始音频或包含 base64 音频的 JSON。在可能的情况下，FFmpeg 会将音频转换为 16 kHz 单声道。`POST /v1/chat/completions` 仅接受用于转录的内嵌音频数据 URL。`GET /health` 报告服务器状态和默认模型，并不表明所有模型权重均已加载。

## 离线使用与隐私

* 模型权重不随软件附带，首次使用时会从 Hugging Face 下载。在设置 `HF_HUB_OFFLINE=1` 之前，请用你需要的每个模型各转录一段样本。只有当前的语音模型会保留在内存中，切换检查点时会从磁盘重新加载权重。使用 `--no-preload` 可延迟加载默认模型。
* 请让服务器仅绑定在 `127.0.0.1` 上。服务器没有身份验证。音频和转录文件可能保留在 `--workdir`（默认为 `~/.cache/mlx-asr-server`）下。可选的 `--log-dir` 会记录原始转录文本和处理后的转录文本。请保护好这些目录。
* 请求只返回一份最终转录结果，不支持流式输出。音频预处理和语音识别一次只处理一个请求。

## 测试与许可证

自动化测试无需模型权重即可运行：

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

服务器采用 [MIT 许可证](LICENSE)。模型权重有各自的许可证。
