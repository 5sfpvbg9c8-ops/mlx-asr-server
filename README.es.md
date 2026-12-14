# mlx-asr-server

[English](README.md) · [简体中文](README.zh-CN.md) · [Français](README.fr.md) · **Español** · [Русский](README.ru.md) · [العربية](README.ar.md)

Transcriba audio en un Mac con Apple Silicon mediante un endpoint HTTP compatible con OpenAI. Use el mismo cliente de dictado y elija de forma independiente un modelo de voz, un motor de puntuación y un método de limpieza de texto. La canalización predeterminada no requiere clave de API y no envía audio ni texto a ningún servicio en la nube.

## Inicio rápido

Instale Python 3.10 o posterior y FFmpeg. Ejecute estos comandos en Terminal:

```sh
brew install ffmpeg
git clone https://github.com/5sfpvbg9c8-ops/mlx-asr-server.git
cd mlx-asr-server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx]'
mlx-asr-server --config examples/multilingual.json
```

En otra terminal, sustituya `clip.wav` por su archivo y `fr` por el idioma hablado:

```sh
curl -s http://127.0.0.1:11437/v1/audio/transcriptions \
  -F file=@clip.wav -F language=fr -F model=auto
```

La respuesta es JSON con un campo `text`. Por ejemplo, nuestra prueba en francés devolvió:

```json
{"text":"Bonjour, il fait beau ce matin, allons au marché."}
```

## Elección de idioma y modelo

La [configuración multilingüe](examples/multilingual.json) enruta las solicitudes según el código de idioma que usted indique. Estas son las rutas probadas con muestras breves de voz sintética, no pruebas de precisión.

| Idioma | Código | Modelo de voz |
|---|---|---|
| Chino | `zh` | Fun-ASR-Nano |
| Inglés | `en` | Parakeet v3 |
| Francés | `fr` | Parakeet v3 |
| Español | `es` | Parakeet v3 |
| Ruso | `ru` | Parakeet v3 |
| Árabe | `ar` | Qwen3-ASR |

* Establezca `model=auto` u omita el modelo para usar la ruta del idioma. Las etiquetas regionales como `fr-CA` usan el idioma base. El enrutador no escucha el audio para deducir su idioma. Si no hay una ruta coincidente, usa el modelo predeterminado.
* Establezca `model` con un ID configurado para anular el enrutamiento. Consulte `GET /v1/models` para ver los ID permitidos. Añada puntos de control adicionales a `stt.models`. Las solicitudes con otros ID devuelven HTTP 400 en lugar de descargar pesos arbitrarios.
* Sin archivo de configuración, el valor predeterminado es `mlx-community/Fun-ASR-Nano-2512`. Use `--model` para definir el modelo predeterminado y `--language` para proporcionar una indicación de idioma que falte. La compatibilidad de los modelos con las indicaciones y con `--hotwords` (un término por línea) varía.

## Configuración de las tres etapas

Copie el JSON de ejemplo e inicie el servidor con `--config your-file.json`. Cambie una sección a la vez. Solo el operador del servidor puede definir complementos y URL de servicio.

### 1. Reconocimiento de voz

Use un ID de punto de control compatible con `mlx-audio` o un directorio de modelo local en `stt.model`, `stt.routes` o `stt.models`. Por ejemplo, para usar FireRedASR2-AED sin un archivo de enrutamiento:

```sh
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

### 2. Puntuación

* El valor predeterminado de `punctuation.backend` es `auto`: conserva la puntuación nativa, excepto con FireRedASR2-AED, donde [FireRedPunc](https://huggingface.co/FireRedTeam/FireRedPunc) se ejecuta localmente en la CPU. El primer resultado no vacío descarga una [exportación ONNX fijada](https://huggingface.co/jiangzhuo9357/fireredpunc-onnx/tree/21ae0448b33874552d0c69dfcb0f1db45edf3f79) de unos 163 MB. La puntuación es una predicción y puede ser incorrecta.
* `native`, `off` o `--no-punc` omite la puntuación adicional. `firered` la fuerza para todos los modelos. Para un paquete local, apunte `punctuation.model` a un directorio que contenga `tokenizer.json` y `punc.q8w.onnx`.
* Para un motor distinto, use `custom` y establezca `punctuation.callable` con un `module:function` instalado. Se ejecuta como `fn(text, model_id, **options)` y debe devolver una cadena de texto. Indique la configuración en `punctuation.options`. Cargue solo código de confianza: los complementos se ejecutan dentro del proceso del servidor.

### 3. Limpieza de la transcripción

El valor predeterminado de `cleanup.backend` es `rules`. Elimina la salida compuesta únicamente por signos de puntuación, reduce las repeticiones largas y normaliza algunos numerales chinos junto a texto latino. Conserva el árabe y el cirílico. Use `off` para omitir la limpieza o `--no-postprocess` para omitir tanto la puntuación como la limpieza.

Para editar el texto con un modelo local de Ollama, sustituya la sección `cleanup` por el objeto siguiente. Use un modelo instalado en su Mac. `prompt` añade instrucciones al prompt de edición integrado.

```json
{
  "backend": "ollama",
  "model": "gemma3:12b",
  "base_url": "http://127.0.0.1:11434",
  "timeout": 60,
  "prompt": "Preserve names, numbers and the original language."
}
```

Para un servidor de chat compatible con OpenAI, use `backend` = `openai` y un `base_url` que termine en `/v1`. Si es necesario, establezca `api_key_env` con el nombre de una variable de entorno, nunca con la clave misma. Los destinos que no sean de loopback requieren HTTPS y `allow_remote` establecido en `true`. Esto envía el texto de la transcripción a ese servicio y puede generar cargos. Las ediciones del modelo pueden cambiar el significado. Si se agota el tiempo de espera o se produce un fallo, el servidor conserva el texto anterior a la edición.

## Integración del cliente

Instale `openai` por separado para usar el SDK de Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11437/v1", api_key="not-needed")
with open("clip.wav", "rb") as audio:
    result = client.audio.transcriptions.create(model="auto", file=audio, language="fr")
print(result.text)
```

`POST /v1/audio/transcriptions` acepta cargas multipart, audio sin procesar o JSON con audio en base64. FFmpeg convierte el audio a 16 kHz mono cuando es posible. `POST /v1/chat/completions` acepta URL de datos con audio incrustado, solo para transcripción. `GET /health` informa del estado del servidor y del modelo predeterminado, no de si se han cargado todos los pesos.

## Uso sin conexión y privacidad

* Los pesos no se incluyen. Hugging Face los descarga en el primer uso. Transcriba una muestra con cada modelo que necesite antes de establecer `HF_HUB_OFFLINE=1`. Solo el modelo de voz actual permanece en memoria. Al cambiar de checkpoint, los pesos se vuelven a cargar desde el disco. Use `--no-preload` para diferir la carga del modelo predeterminado.
* Mantenga el servidor en `127.0.0.1`. No hay autenticación. Los archivos de audio y de transcripción pueden permanecer en `--workdir` (valor predeterminado: `~/.cache/mlx-asr-server`). La opción `--log-dir` registra las transcripciones sin procesar y procesadas. Proteja esos directorios.
* Las solicitudes devuelven una transcripción final, no un flujo continuo. La preparación del audio y el reconocimiento se ejecutan una solicitud a la vez.

## Pruebas y licencia

Las pruebas automatizadas se ejecutan sin pesos de modelo:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

El servidor utiliza la [licencia MIT](LICENSE). Los pesos de los modelos tienen sus propias licencias.