# Speech recognition

Strata's server can turn speech into text. It is optional and off until you add a `"speech"` section to the run config.
Once it is on:

- `POST /v1/audio/transcriptions` works like OpenAI's endpoint, so apps that send voice to OpenAI can send it to Strata
  instead.
- Audio inside a chat request (`/v1/chat/completions`) or a Responses request (`/v1/responses`) is transcribed. The text
  goes into the prompt in place of the audio, so the model reads what was said.

Without the section nothing changes. A chat request's audio is left out of the prompt, as before, and the server log
now says so. `/v1/responses` refuses audio, as before.

Recognition runs on the **CPU**, so it takes no video memory. The program is [onnx-asr](https://github.com/istupakov/onnx-asr)
(MIT license), which needs no PyTorch or ffmpeg.

## Set it up

1. Install the packages into Strata's `.venv`:

       .venv\Scripts\pip install -r requirements-speech.txt      (Windows)
       .venv/bin/pip install -r requirements-speech.txt          (Linux, Mac)

2. Add a `"speech"` section to the run config (`strata-<model>.json`), next to `"args"`:

   ```json
   "speech": {
     "models": {"ru": "gigaam-v3-e2e-rnnt", "default": "nemo-parakeet-tdt-0.6b-v3"},
     "quantization": "int8",
     "threads": 4,
     "chat_language": "ru"
   }
   ```

3. Start the server again. It prints `speech recognition on the CPU (4 threads): ...`. The models are downloaded from
   Hugging Face the first time they are used (or at the start with `"preload": true`).

## The settings

| key | what it does | default |
|---|---|---|
| `models` | Which model hears which language. The key is a language code (`ru`, `en`, ...) or `default`, which is used for every other language and for requests that name none | (required) |
| `model` | One model for every language, in place of `models` | |
| `quantization` | `int8` for the smaller, faster model files, or `null` for full precision | `null` |
| `threads` | CPU threads for recognition. Keep this low enough to leave cores for the engine's CPU experts | `4` |
| `chat_language` | The language of audio inside a chat or Responses request, which names no language. It picks the model | `default` |
| `vad` | Cut recordings longer than 20 s at pauses (Silero VAD) before recognition. The models read at most 20-30 s at a time | `true` |
| `max_seconds` | The longest recording accepted | `3600` |
| `cache` | How many transcripts to keep. Agents send the whole conversation, with the same recording, on every turn, so each recording is recognized only once | `64` |
| `preload` | Load the models when the server starts, not on the first request | `false` |

A model is an onnx-asr name or `{"model": name, "path": "folder"}` for files that are already on disk (a relative path
is relative to the config's `cwd`). Good choices:

- Russian: `gigaam-v3-e2e-rnnt` (GigaAM v3, with punctuation and capital letters).
- English and the other European languages its model card lists (25, Russian among them): `nemo-parakeet-tdt-0.6b-v3`.

The full list is in onnx-asr's documentation.

## Audio formats

WAV (PCM 8/16/24/32-bit or float, any sample rate, mono or stereo) is read by the server itself. MP3, OGG and FLAC are
read by the `soundfile` package from `requirements-speech.txt`. M4A, WebM and anything else need `ffmpeg` on PATH.

## Using it

    curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@voice.wav -F language=ru

`response_format` can be `json` (the default), `text`, `verbose_json` (with segments and their times), `srt` or
`vtt`. `language` picks the model. `model` is accepted and ignored unless it names one of the config's models exactly.
`prompt` and `temperature` are ignored. `/v1/audio/translations` and `/v1/audio/speech` are not served.

In a chat request, audio is a content part, in OpenAI's form or as a data URL:

```json
{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}
{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,<base64>"}}
```

The model sees the transcript like this:

    <audio_transcript>
    what was said
    </audio_transcript>

Audio given as an `http(s)` URL is refused, because the server does not fetch URLs. Audio that cannot be read is a
400 error that says why. If onnx-asr is missing or a model cannot be loaded, the answer is a 503 with code
`speech_unavailable`.

### Hermes Agent

Hermes' voice messages can be transcribed by Strata. In `~/.hermes/.env`:

    STT_OPENAI_BASE_URL=http://127.0.0.1:8080/v1
    STT_OPENAI_MODEL=whisper-1
    VOICE_TOOLS_OPENAI_KEY=<the server's API key, or any text if it has none>

and in `config.yaml`, `stt: {enabled: true, provider: "openai", language: "ru"}`.

## What is not measured yet

How fast each model runs on the i9-14900K, and how much recognition on nearby cores slows the engine's generation, is
phase 0 of the roadmap and has not been measured. Until it is, keep `threads` at 4 or lower. `/v1/status` shows the
recognizer's totals under `speech_recognition`: recordings, seconds of audio and seconds spent recognizing.
