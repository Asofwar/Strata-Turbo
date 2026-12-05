"""serve/speech.py - speech recognition on the CPU (onnx-asr: GigaAM v3, Parakeet TDT v3, ...), opt-in.

Off unless the config has a "speech" section.  With it:
  * POST /v1/audio/transcriptions takes OpenAI's request (multipart/form-data: file, model, language, prompt,
    response_format json|text|verbose_json|srt|vtt) and answers in OpenAI's shapes;
  * an audio part in a chat or Responses request ({"type": "input_audio", "input_audio": {"data": <base64>,
    "format": "wav"}}, or {"type": "audio_url", "audio_url": {"url": "data:audio/...;base64,..."}}) is transcribed
    and goes into the prompt as text, marked as a transcript (AUDIO_OPEN / AUDIO_CLOSE).  Without the section a chat
    request's audio part is left out as before (the server says so in its log) and /v1/responses refuses it.

The recognizer runs on the CPU with a fixed number of threads ("threads", default 4) so that it leaves the cores the
text engine's CPU experts use; one recording is recognized at a time.  A recording longer than LONG_S is cut at
pauses by Silero VAD first (the models read at most 20-30 s at once).  Transcripts are kept by the audio's SHA-256,
because agents send the whole conversation, with the same recording, on every turn.

The config's "speech" section (paths are relative to the config's cwd):
  {"models": {"ru": "gigaam-v3-e2e-rnnt", "default": "nemo-parakeet-tdt-0.6b-v3"},   (or "model": one name)
   "quantization": "int8", "threads": 4, "vad": true, "max_seconds": 3600, "cache": 64, "preload": false,
   "chat_language": "ru"}
A model is an onnx-asr name (downloaded from Hugging Face on first use) or {"model": name, "path": dir,
"quantization": ...} for files already on disk.  A request's language ("ru", "ru-RU", "russian") picks the model
of that key; any other language, or none, takes "default".  Audio inside a conversation names no language, so it
takes "chat_language"'s model (none: "default").

Audio: WAV (PCM 8/16/24/32-bit or float) is read here; FLAC, OGG, MP3, ... are read with the soundfile package when
it is installed, else with ffmpeg when it is on PATH.
"""
from __future__ import annotations

import base64
import binascii
import collections
import hashlib
import re
import shutil
import struct
import subprocess
import threading
import time

AUDIO_OPEN = "<audio_transcript>"
AUDIO_CLOSE = "</audio_transcript>"
NO_SPEECH = "(no speech was recognized)"
AUDIO_PARTS = ("input_audio", "audio_url")
FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
LONG_S = 20.0                  # past this a recording is cut at pauses (VAD) before it is recognized
RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000)     # the rates onnx-asr resamples itself
# language names clients send (OpenAI's verbose_json answers with these) -> the ISO 639-1 code a config key uses
LANGUAGE_NAMES = {"russian": "ru", "english": "en", "ukrainian": "uk", "german": "de", "french": "fr",
                  "spanish": "es", "italian": "it", "polish": "pl", "portuguese": "pt", "dutch": "nl"}


class SpeechError(ValueError):
    """A request the recognizer refuses (400): unreadable audio, a bad field, a recording that is too long."""


class SpeechUnavailable(RuntimeError):
    """The recognizer cannot run (503): onnx-asr is not installed, or the model could not be loaded."""


# ------------------------------------------------------------------------------------------------------- decoding
def _wav(raw: bytes):
    """A RIFF/WAVE file -> (float32 samples, mono, from -1 to 1; sample rate).  PCM 8/16/24/32-bit, IEEE float 32/64
    and WAVE_FORMAT_EXTENSIBLE of either."""
    import numpy as np
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
            break
        pos += 8 + size + (size & 1)
    if fmt is None or data is None or len(fmt) < 16:
        raise SpeechError("the WAV file has no fmt or data chunk")
    tag, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if channels < 1 or rate < 1000 or bits not in (8, 16, 24, 32, 64):
        raise SpeechError(f"unreadable WAV header ({channels} channels, {rate} Hz, {bits} bits)")
    width = bits // 8
    data = data[:len(data) - len(data) % (width * channels)]
    if tag == 3 and bits in (32, 64):
        x = np.frombuffer(data, dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
    elif tag == 1 and bits == 8:
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / float(1 << 23)
    elif tag == 1 and bits in (16, 32):
        x = np.frombuffer(data, dtype=f"<i{width}").astype(np.float32) / float(1 << (bits - 1))
    else:
        raise SpeechError(f"WAV encoding {tag} with {bits} bits is not read: send PCM or float WAV")
    x = x.reshape(-1, channels)
    return (x.mean(axis=1) if channels > 1 else x[:, 0]).astype(np.float32), rate


def _soundfile(raw: bytes):
    try:
        import soundfile
    except ImportError:
        return None
    import io
    import numpy as np
    try:
        x, rate = soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:                                   # noqa: BLE001 - libsndfile's errors: try ffmpeg next
        return None
    return x.mean(axis=1).astype(np.float32), int(rate)


def _ffmpeg(raw: bytes, timeout_s: float):
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    import numpy as np
    try:
        # the pipe only: a playlist format (HLS, concat) in the upload must not make ffmpeg open files or URLs
        p = subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe",
                            "-i", "pipe:0", "-map", "0:a:0", "-f", "f32le",
                            "-ac", "1", "-ar", "16000", "pipe:1"], input=raw, capture_output=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SpeechError(f"ffmpeg could not read the audio ({e})") from None
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
        raise SpeechError(f"ffmpeg could not read the audio: {tail[0]}")
    return np.frombuffer(p.stdout[:len(p.stdout) - len(p.stdout) % 4], dtype="<f4").astype(np.float32), 16000


def decode(raw: bytes, timeout_s: float = 120.0):
    """Audio file bytes -> (float32 mono samples, sample rate)."""
    if not raw:
        raise SpeechError("the audio is empty")
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return _wav(raw)
    for read in (_soundfile, lambda b: _ffmpeg(b, timeout_s)):
        got = read(raw)
        if got is not None:
            return got
    raise SpeechError("only WAV audio can be read on this server: install ffmpeg (or the soundfile package) for "
                      "MP3, OGG, FLAC, M4A and WebM")


def resample(x, rate: int):
    """Samples at a rate onnx-asr does not resample itself -> 16 kHz (linear: speech keeps what it needs)."""
    import numpy as np
    if rate in RATES or len(x) == 0:
        return x, rate
    n = max(1, int(round(len(x) * 16000 / rate)))
    return np.interp(np.arange(n) * (rate / 16000), np.arange(len(x)), x).astype(np.float32), 16000


# -------------------------------------------------------------------------------------------------------- backend
class OnnxAsr:
    """One onnx-asr model on the CPU (and the Silero VAD for long recordings), loaded on first use."""

    def __init__(self, spec: dict, threads: int):
        self.name = spec["model"]
        self.spec = spec
        self.threads = threads
        self.model = None
        self.vad_model = None

    def _session(self):
        import onnxruntime as rt
        so = rt.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        return so

    def load(self):
        if self.model is not None:
            return
        try:
            import onnx_asr
        except ImportError:
            raise SpeechUnavailable("speech recognition needs the onnx-asr package: run "
                                    "`.venv\\Scripts\\pip install -r requirements-speech.txt` (Windows) or "
                                    "`.venv/bin/pip install -r requirements-speech.txt`") from None
        try:
            self.model = onnx_asr.load_model(self.name, self.spec.get("path"), quantization=self.spec.get("quantization"),
                                             sess_options=self._session(), providers=["CPUExecutionProvider"])
        except Exception as e:                          # noqa: BLE001 - a download or a file that is not there
            raise SpeechUnavailable(f"the speech model {self.name} could not be loaded: {e}") from None

    def _kw(self, language):
        # only Whisper and Canary take a language; the others refuse the keyword
        return {"language": language} if language and re.search(r"whisper|canary", self.name) else {}

    def recognize(self, x, rate: int, language: str | None):
        self.load()
        return str(self.model.recognize(x, sample_rate=rate, **self._kw(language))).strip()

    def segments(self, x, rate: int, language: str | None):
        """[(start s, end s, text)] of a long recording, cut at pauses."""
        self.load()
        if self.vad_model is None:
            import onnx_asr
            self.vad_model = onnx_asr.load_vad("silero", sess_options=self._session(),
                                               providers=["CPUExecutionProvider"])
        out = self.model.with_vad(self.vad_model, max_speech_duration_s=LONG_S).recognize(
            x, sample_rate=rate, **self._kw(language))
        return [(float(s.start), float(s.end), str(s.text).strip()) for s in out]


# ---------------------------------------------------------------------------------------------------------- speech
def _spec(value, where: str, base: dict) -> dict:
    if isinstance(value, str) and value.strip():
        return {"model": value.strip(), "quantization": base.get("quantization")}
    if isinstance(value, dict) and isinstance(value.get("model"), str) and value["model"].strip():
        return {"quantization": base.get("quantization"), **value}
    raise ValueError(f"speech {where}: an onnx-asr model name, or {{\"model\": name, \"path\": dir}}")


def language_key(language) -> str | None:
    """"ru", "ru-RU", "RU_ru" or "russian" -> "ru"; nothing -> None."""
    if not isinstance(language, str) or not language.strip():
        return None
    key = language.strip().lower()
    return LANGUAGE_NAMES.get(key, re.split(r"[-_]", key)[0])


class Speech:
    """The config's "speech" section: its models by language, the recognizer's lock and the transcripts kept."""

    def __init__(self, cfg: dict, backend=OnnxAsr, log=print):
        if not isinstance(cfg, dict):
            raise ValueError("speech: an object, e.g. {\"model\": \"gigaam-v3-e2e-rnnt\"}")
        models = cfg.get("models")
        if models is None and cfg.get("model") is not None:
            models = {"default": cfg["model"]}
        if not isinstance(models, dict) or not models:
            raise ValueError("speech: \"model\" (one name) or \"models\" ({\"ru\": ..., \"default\": ...})")
        self.threads = _int(cfg, "threads", 4, 1, 256)
        self.max_seconds = _int(cfg, "max_seconds", 3600, 1, 86400)
        self.cache_size = _int(cfg, "cache", 64, 0, 100000)
        self.vad = cfg.get("vad") is not False
        # the language of audio in a conversation (a chat request names none): its model, e.g. "ru" for GigaAM
        self.chat_language = cfg.get("chat_language") if isinstance(cfg.get("chat_language"), str) else None
        self.models = {}
        for key, value in models.items():
            spec = _spec(value, f"models.{key}", cfg)
            k = "default" if key == "default" else language_key(key)
            self.models[k] = backend(spec, self.threads)
        if "default" not in self.models:                # the first one listed answers the other languages
            self.models["default"] = next(iter(self.models.values()))
        self.lock = threading.Lock()
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.totals = {"recordings": 0, "audio_s": 0.0, "busy_s": 0.0, "cached": 0, "failed": 0}
        self.log = log
        if cfg.get("preload"):
            threading.Thread(target=self._preload, name="speech-preload", daemon=True).start()

    def _preload(self):
        for m in dict.fromkeys(self.models.values()):
            try:
                with self.lock:
                    m.load()
                self.log(f"[strata] speech model {m.name} loaded", flush=True)
            except SpeechUnavailable as e:
                self.log(f"[strata] {e}", flush=True)

    def describe(self) -> str:
        return ", ".join(f"{k}: {m.name}" for k, m in self.models.items())

    def status(self) -> dict:
        return {"enabled": True, "models": {k: m.name for k, m in self.models.items()},
                "threads": self.threads, **{k: round(v, 1) if isinstance(v, float) else v for k, v in self.totals.items()}}

    def pick(self, language=None, model=None):
        """The backend for a request: a model it names exactly, else the one for its language, else "default"."""
        for m in self.models.values():
            if model and m.name == model:
                return m
        return self.models.get(language_key(language)) or self.models["default"]

    def transcribe(self, raw: bytes, language=None, model=None) -> dict:
        """Audio file bytes -> {"text", "language", "duration", "segments": [{"start", "end", "text"}], "model"}."""
        m = self.pick(language, model)
        key = (hashlib.sha256(raw).hexdigest(), m.name, language_key(language))
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
                self.totals["cached"] += 1
                return hit
        x, rate = decode(raw)
        duration = len(x) / float(rate)
        if duration > self.max_seconds:
            raise SpeechError(f"the recording is {duration:.0f} s long; this server takes at most {self.max_seconds} s "
                              "(\"max_seconds\" in the config's speech section)")
        x, rate = resample(x, rate)
        lang = language_key(language)
        t0 = time.perf_counter()
        with self.lock:
            try:
                if self.vad and duration > LONG_S:
                    segs = [s for s in m.segments(x, rate, lang) if s[2]]
                else:
                    text = m.recognize(x, rate, lang) if len(x) else ""
                    segs = [(0.0, duration, text)] if text else []
            except (SpeechError, SpeechUnavailable):
                self.totals["failed"] += 1
                raise
            except Exception as e:                      # noqa: BLE001 - onnxruntime's own errors
                self.totals["failed"] += 1
                raise SpeechUnavailable(f"speech recognition failed: {type(e).__name__}: {e}") from None
            busy = time.perf_counter() - t0
            out = {"text": " ".join(s[2] for s in segs).strip(), "language": lang, "duration": round(duration, 3),
                   "segments": [{"id": i, "start": round(a, 3), "end": round(b, 3), "text": t}
                                for i, (a, b, t) in enumerate(segs)],
                   "model": m.name, "seconds": round(busy, 3)}
            self.totals["recordings"] += 1
            self.totals["audio_s"] += duration
            self.totals["busy_s"] += busy
            if self.cache_size:
                self.cache[key] = out
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        self.log(f"[strata] speech: {duration:.1f} s of audio in {busy:.2f} s ({m.name})", flush=True)
        return out


def _int(cfg, key, default, lo, hi):
    v = cfg.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"speech \"{key}\": a whole number from {lo} to {hi}")
    return v


# --------------------------------------------------------------------------------------------- /v1/audio/transcriptions
def multipart(body: bytes, content_type: str) -> dict:
    """A multipart/form-data body -> {field: str} plus "file": (filename, bytes) for the one file part."""
    m = re.search(r'boundary="?([^";]+)"?', content_type or "", re.I)
    if not content_type.lower().startswith("multipart/form-data") or not m:
        raise SpeechError("send the audio as multipart/form-data with a \"file\" field, as OpenAI's API takes it")
    sep = b"--" + m.group(1).encode("latin-1")
    fields = {}
    for chunk in body.split(sep)[1:]:
        if chunk.startswith(b"--"):
            break
        head, found, value = chunk.partition(b"\r\n\r\n")
        if not found:
            continue
        if value.endswith(b"\r\n"):
            value = value[:-2]
        disp = next((ln for ln in head.decode("utf-8", "replace").split("\r\n")
                     if ln.lower().startswith("content-disposition:")), "")
        name = re.search(r'\bname="([^"]*)"', disp)
        if not name:
            continue
        filename = re.search(r'\bfilename="([^"]*)"', disp)
        if filename is not None:
            fields[name.group(1)] = (filename.group(1) or "audio", value)
        else:
            fields[name.group(1)] = value.decode("utf-8", "replace")
    return fields


def parse_request(fields: dict) -> dict:
    f = fields.get("file")
    if not isinstance(f, tuple):
        raise SpeechError("file: the audio file (a multipart file field)")
    fmt = fields.get("response_format") or "json"
    if fmt not in FORMATS:
        raise SpeechError(f"response_format: one of {', '.join(FORMATS)}")
    return {"name": f[0], "audio": f[1], "language": fields.get("language") or None,
            "model": fields.get("model") or None, "response_format": fmt}


def _stamp(t: float, sep: str) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def response(result: dict, fmt: str):
    """(content type, body) in OpenAI's shapes."""
    if fmt == "text":
        return "text/plain; charset=utf-8", result["text"] + "\n"
    if fmt in ("srt", "vtt"):
        sep = "," if fmt == "srt" else "."
        cues = [(f"{i + 1}\n" if fmt == "srt" else "") + f"{_stamp(s['start'], sep)} --> {_stamp(s['end'], sep)}\n"
                f"{s['text']}\n" for i, s in enumerate(result["segments"])]
        head = "" if fmt == "srt" else "WEBVTT\n\n"
        return ("application/x-subrip" if fmt == "srt" else "text/vtt") + "; charset=utf-8", head + "\n".join(cues)
    usage = {"type": "duration", "seconds": max(1, int(round(result["duration"])))}
    if fmt == "verbose_json":
        return "application/json", {"task": "transcribe", "language": result["language"],
                                    "duration": result["duration"], "text": result["text"],
                                    "segments": result["segments"], "usage": usage}
    return "application/json", {"text": result["text"], "usage": usage}


# ------------------------------------------------------------------------------------------- audio in a conversation
def _audio_bytes(part: dict, where: str) -> bytes:
    if part.get("type") == "input_audio":
        audio = part.get("input_audio")
        data = audio.get("data") if isinstance(audio, dict) else None
    else:
        url = part.get("audio_url")
        data = url.get("url") if isinstance(url, dict) else url
        if isinstance(data, str) and not data.startswith("data:"):
            raise SpeechError(f"{where}.audio_url: only data: URLs (data:audio/...;base64,...) are read; this server "
                              "does not fetch URLs")
    if not isinstance(data, str) or not data:
        raise SpeechError(f"{where}: the audio's base64 data is missing")
    if data.startswith("data:"):
        head, sep, data = data[5:].partition(",")
        if not sep or not head.endswith(";base64"):
            raise SpeechError(f"{where}: a base64 data: URL (data:audio/wav;base64,...)")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise SpeechError(f"{where}: the audio is not valid base64") from None


def transcript_text(result: dict) -> str:
    return f"{AUDIO_OPEN}\n{result['text'] or NO_SPEECH}\n{AUDIO_CLOSE}"


def _conversation(req: dict):
    """(content list, where) for every message content that is a list: chat's messages, Responses' input items."""
    for key in ("messages", "input"):
        items = req.get(key)
        if not isinstance(items, list):
            continue
        for i, item in enumerate(items):
            if isinstance(item, dict) and isinstance(item.get("content"), list):
                yield item, f"{key}[{i}].content"


def count_audio(req: dict) -> int:
    return sum(1 for item, _ in _conversation(req) for p in item["content"]
               if isinstance(p, dict) and p.get("type") in AUDIO_PARTS)


def hear(req: dict, speech: Speech) -> tuple[dict, int]:
    """A chat or Responses request with its audio parts replaced by their transcripts (text parts) -> (request,
    recordings).  The request given is not changed: the messages that carry audio are copied."""
    found = count_audio(req)
    if not found:
        return req, 0
    out = dict(req)
    for key in ("messages", "input"):
        if isinstance(req.get(key), list):
            out[key] = list(req[key])
    for item, where in list(_conversation(out)):
        if not any(isinstance(p, dict) and p.get("type") in AUDIO_PARTS for p in item["content"]):
            continue
        key, i = where.split("[")[0], int(where.split("[")[1].split("]")[0])
        parts = []
        for j, p in enumerate(item["content"]):
            if isinstance(p, dict) and p.get("type") in AUDIO_PARTS:
                result = speech.transcribe(_audio_bytes(p, f"{where}[{j}]"), speech.chat_language)
                parts.append({"type": "text", "text": transcript_text(result)})
            else:
                parts.append(p)
        out[key][i] = {**item, "content": parts}
    return out, found
