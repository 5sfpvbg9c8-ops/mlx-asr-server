# mlx-asr-server

[English](README.md) · [简体中文](README.zh-CN.md) · **Français** · [Español](README.es.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

Transcrivez de l'audio sur un Mac Apple Silicon via un point de terminaison HTTP compatible OpenAI. Utilisez le même client de dictée et choisissez indépendamment un modèle vocal, un moteur de ponctuation et une méthode de nettoyage du texte. Le pipeline par défaut ne nécessite aucune clé d'API et n'envoie ni audio ni texte à un service cloud.

## Démarrage rapide

Installez Python 3.10 ou version ultérieure et FFmpeg. Exécutez ces commandes dans le Terminal :

```sh
brew install ffmpeg
git clone https://github.com/5sfpvbg9c8-ops/mlx-asr-server.git
cd mlx-asr-server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx]'
mlx-asr-server --config examples/multilingual.json
```

Dans un autre terminal, remplacez `clip.wav` par votre fichier et `fr` par la langue parlée :

```sh
curl -s http://127.0.0.1:11437/v1/audio/transcriptions \
  -F file=@clip.wav -F language=fr -F model=auto
```

La réponse est au format JSON avec un champ `text`. Par exemple, notre test en français a renvoyé :

```json
{"text":"Bonjour, il fait beau ce matin, allons au marché."}
```

## Choisir une langue et un modèle

La [configuration multilingue](examples/multilingual.json) achemine les requêtes selon le code de langue que vous fournissez. Ces routes ont été testées avec de courts échantillons de parole synthétique ; il ne s'agit pas de benchmarks de précision.

| Langue | Code | Modèle vocal |
|---|---|---|
| Chinois | `zh` | Fun-ASR-Nano |
| Anglais | `en` | Parakeet v3 |
| Français | `fr` | Parakeet v3 |
| Espagnol | `es` | Parakeet v3 |
| Russe | `ru` | Parakeet v3 |
| Arabe | `ar` | Qwen3-ASR |

* Définissez `model=auto` ou omettez le modèle pour utiliser la route de langue. Les balises régionales comme `fr-CA` utilisent la langue de base. Le routeur n'écoute pas l'audio pour deviner sa langue. En l'absence de route correspondante, il utilise le modèle par défaut.
* Définissez `model` sur un ID configuré pour contourner le routage. Consultez `GET /v1/models` pour connaître les ID autorisés. Ajoutez des points de contrôle supplémentaires à `stt.models`. Les requêtes portant sur d'autres ID renvoient une erreur HTTP 400 au lieu de télécharger des poids arbitraires.
* Sans fichier de configuration, la valeur par défaut est `mlx-community/Fun-ASR-Nano-2512`. Utilisez `--model` pour définir le modèle par défaut et `--language` pour fournir un indice de langue manquant. La prise en charge des indices et de `--hotwords` (un terme par ligne) varie selon le modèle.

## Configurer les trois étapes

Copiez l'exemple JSON et démarrez le serveur avec `--config your-file.json`. Modifiez une section à la fois. Seul l'opérateur du serveur peut définir les plugins et les URL de service.

### 1. Reconnaissance vocale

Utilisez un ID de point de contrôle compatible `mlx-audio` ou un répertoire de modèle local dans `stt.model`, `stt.routes` ou `stt.models`. Par exemple, pour utiliser FireRedASR2-AED sans fichier de routage :

```sh
mlx-asr-server --model mlx-community/FireRedASR2-AED-mlx
```

### 2. Ponctuation

* `punctuation.backend` a pour valeur par défaut `auto` : conserver la ponctuation native, sauf pour FireRedASR2-AED, pour lequel [FireRedPunc](https://huggingface.co/FireRedTeam/FireRedPunc) s'exécute localement sur le CPU. Le premier résultat non vide déclenche le téléchargement d'un [export ONNX épinglé](https://huggingface.co/jiangzhuo9357/fireredpunc-onnx/tree/21ae0448b33874552d0c69dfcb0f1db45edf3f79) d'environ 163 Mo. La ponctuation est prédite et peut être erronée.
* `native`, `off` ou `--no-punc` désactive la ponctuation supplémentaire. `firered` l'impose pour tous les modèles. Pour un paquet local, faites pointer `punctuation.model` vers un répertoire contenant `tokenizer.json` et `punc.q8w.onnx`.
* Pour un moteur différent, utilisez `custom` et définissez `punctuation.callable` sur un `module:function` installé. Il s'exécute comme `fn(text, model_id, **options)` et doit renvoyer une chaîne de caractères. Fournissez les paramètres dans `punctuation.options`. Ne chargez que du code de confiance : les plugins s'exécutent dans le processus du serveur.

### 3. Nettoyage de la transcription

La valeur par défaut de `cleanup.backend` est `rules`. Elle supprime les sorties constituées uniquement de ponctuation, réduit les longues répétitions et normalise certains chiffres chinois situés à côté de texte latin. Elle préserve l'arabe et le cyrillique. Utilisez `off` pour ignorer le nettoyage ou `--no-postprocess` pour contourner à la fois la ponctuation et le nettoyage.

Pour modifier le texte avec un modèle Ollama local, remplacez la section `cleanup` par l'objet ci-dessous. Utilisez un modèle installé sur votre Mac. `prompt` ajoute des instructions au prompt d'édition intégré.

```json
{
  "backend": "ollama",
  "model": "gemma3:12b",
  "base_url": "http://127.0.0.1:11434",
  "timeout": 60,
  "prompt": "Preserve names, numbers and the original language."
}
```

Pour un serveur de chat compatible OpenAI, utilisez `backend` = `openai` et un `base_url` se terminant par `/v1`. Si nécessaire, définissez `api_key_env` sur le nom d'une variable d'environnement, jamais sur la clé elle-même. Les destinations hors boucle locale exigent HTTPS et `allow_remote` défini sur `true`. Cela envoie le texte de la transcription à ce service et peut entraîner des frais. Les modifications effectuées par le modèle peuvent changer le sens. En cas de dépassement de délai ou d'échec, le serveur conserve le texte antérieur à la modification.

## Intégration côté client

Installez `openai` séparément pour utiliser le SDK Python :

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11437/v1", api_key="not-needed")
with open("clip.wav", "rb") as audio:
    result = client.audio.transcriptions.create(model="auto", file=audio, language="fr")
print(result.text)
```

`POST /v1/audio/transcriptions` accepte les envois multipart, l'audio brut ou du JSON contenant de l'audio en base64. FFmpeg convertit l'audio en mono 16 kHz lorsque c'est possible. `POST /v1/chat/completions` accepte les URL de données audio intégrées, uniquement pour la transcription. `GET /health` indique l'état du serveur et le modèle par défaut, mais pas si tous les poids sont chargés.

## Utilisation hors ligne et confidentialité

* Les poids ne sont pas fournis avec le logiciel. Hugging Face les télécharge à la première utilisation. Transcrivez un échantillon avec chaque modèle nécessaire avant de définir `HF_HUB_OFFLINE=1`. Seul le modèle vocal actuel reste en mémoire. Le changement de checkpoint recharge les poids depuis le disque. Utilisez `--no-preload` pour différer le chargement du modèle par défaut.
* Maintenez le serveur sur `127.0.0.1`. Il n'y a pas d'authentification. Les fichiers audio et de transcription peuvent subsister sous `--workdir` (par défaut `~/.cache/mlx-asr-server`). L'option `--log-dir` journalise les transcriptions brutes et traitées. Protégez ces répertoires.
* Les requêtes renvoient une seule transcription finale, sans flux. La préparation audio et la transcription s'exécutent une requête à la fois.

## Tests et licence

Les tests automatisés s'exécutent sans poids de modèle :

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

Le serveur est distribué sous la [licence MIT](LICENSE). Les poids des modèles ont leurs propres licences.