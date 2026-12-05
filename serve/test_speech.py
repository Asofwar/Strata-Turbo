"""Speech recognition (serve/speech.py): reading audio, the config, the transcript cache, OpenAI's
/v1/audio/transcriptions shapes, and audio parts in chat and Responses requests, over HTTP with the mock engine and a
stand-in recognizer (no onnx-asr, no model download).

    python -m serve.test_speech
"""
import base64
import io
import json
import shutil
import struct
import subprocess
import unittest
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from serve import speech as speech_api
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


def tone(seconds=1.0, rate=16000, channels=1, width=2) -> bytes:
    """A PCM WAV file of a 440 Hz tone."""
    t = np.arange(int(seconds * rate)) / rate
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    x = np.repeat(x[:, None], channels, axis=1)
    if width == 1:
        data = (x * 127 + 128).astype(np.uint8).tobytes()
    else:
        data = (x * (2 ** (8 * width - 1) - 1)).astype(f"<i{width}").tobytes() if width != 3 else b"".join(
            int(v).to_bytes(3, "little", signed=True) for v in (x.ravel() * (2 ** 23 - 1)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(data)
    return buf.getvalue()


def float_wav(x: np.ndarray, rate=16000, extensible=False) -> bytes:
    data = x.astype("<f4").tobytes()
    if extensible:
        fmt = struct.pack("<HHIIHHHHI16s", 0xFFFE, 1, rate, rate * 4, 4, 32, 22, 32, 0,
                          struct.pack("<H", 3) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71")
    else:
        fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


class Fake:
    """A stand-in recognizer: says which model heard how many seconds."""
    calls = []

    def __init__(self, spec, threads):
        self.name = spec["model"]
        self.spec = spec
        self.threads = threads

    def load(self):
        pass

    def recognize(self, x, rate, language):
        Fake.calls.append((self.name, "recognize", round(len(x) / rate, 2), language))
        return f"{self.name} heard {len(x) / rate:.1f} s"

    def segments(self, x, rate, language):
        Fake.calls.append((self.name, "segments", round(len(x) / rate, 2), language))
        n = len(x) / rate
        return [(0.0, n / 2, "first half"), (n / 2, n, "second half"), (n, n, "")]


def speech(**cfg):
    Fake.calls = []
    return speech_api.Speech({"models": {"ru": "giga", "default": "para"}, **cfg}, backend=Fake, log=lambda *a, **k: None)


class Decode(unittest.TestCase):
    def test_pcm_widths_and_channels(self):
        for width in (1, 2, 3, 4):
            for channels in (1, 2):
                with self.subTest(width=width, channels=channels):
                    x, rate = speech_api.decode(tone(0.5, 22050, channels, width))
                    self.assertEqual((rate, len(x), x.dtype), (22050, 11025, np.float32))
                    self.assertAlmostEqual(float(np.abs(x).max()), 0.5, delta=0.02)

    def test_float_wav(self):
        x0 = np.linspace(-0.25, 0.25, 800, dtype=np.float32)
        for ext in (False, True):
            x, rate = speech_api.decode(float_wav(x0, extensible=ext))
            self.assertEqual(rate, 16000)
            np.testing.assert_array_equal(x, x0)

    def test_unreadable(self):
        with self.assertRaises(speech_api.SpeechError):
            speech_api.decode(b"")
        with self.assertRaises(speech_api.SpeechError):
            speech_api.decode(b"RIFF\0\0\0\0WAVEjunk")
        with mock.patch.object(speech_api, "_soundfile", lambda raw: None), \
                mock.patch.object(speech_api.shutil, "which", lambda exe: None):
            with self.assertRaises(speech_api.SpeechError) as e:
                speech_api.decode(b"ID3 not a wav")
            self.assertIn("ffmpeg", str(e.exception))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not on PATH")
    def test_other_formats_through_ffmpeg(self):
        flac = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-f", "flac", "pipe:1"],
                              input=tone(1.0, 44100), capture_output=True, check=True).stdout
        with mock.patch.object(speech_api, "_soundfile", lambda raw: None):
            x, rate = speech_api.decode(flac)
        self.assertEqual(rate, 16000)
        self.assertAlmostEqual(len(x) / rate, 1.0, delta=0.05)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not on PATH")
    def test_a_playlist_opens_no_files(self):
        """An HLS playlist as the upload must not make ffmpeg read a local file (or fetch a URL)."""
        m3u8 = b"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n"
        with mock.patch.object(speech_api, "_soundfile", lambda raw: None):
            with self.assertRaises(speech_api.SpeechError):
                speech_api.decode(m3u8)

    def test_resample(self):
        x = np.zeros(12000, dtype=np.float32)
        self.assertEqual(speech_api.resample(x, 48000)[1], 48000)      # onnx-asr resamples this one itself
        y, rate = speech_api.resample(x, 12000)
        self.assertEqual((rate, len(y)), (16000, 16000))


class Config(unittest.TestCase):
    def test_models_by_language(self):
        s = speech()
        self.assertEqual(s.pick("ru").name, "giga")
        self.assertEqual(s.pick("ru-RU").name, "giga")
        self.assertEqual(s.pick("Russian").name, "giga")
        self.assertEqual(s.pick("en").name, "para")
        self.assertEqual(s.pick(None).name, "para")
        self.assertEqual(s.pick("en", model="giga").name, "giga")       # a model named exactly wins
        self.assertEqual(s.threads, 4)

    def test_one_model(self):
        s = speech_api.Speech({"model": "gigaam-v3-e2e-rnnt", "threads": 2}, backend=Fake)
        self.assertEqual((s.pick("en").name, s.threads), ("gigaam-v3-e2e-rnnt", 2))
        s = speech_api.Speech({"models": {"ru": {"model": "giga", "path": "/m"}}}, backend=Fake)
        self.assertEqual((s.pick("de").name, s.pick("de").spec["path"]), ("giga", "/m"))

    def test_refused(self):
        for cfg in ({}, {"models": {}}, {"model": ""}, {"models": {"ru": 5}}, {"model": "x", "threads": 0},
                    {"model": "x", "threads": True}, {"model": "x", "max_seconds": "1"}, "x"):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                speech_api.Speech(cfg, backend=Fake)


class Transcribe(unittest.TestCase):
    def test_short_and_cached(self):
        s = speech()
        wav = tone(2.0)
        r = s.transcribe(wav, "ru")
        self.assertEqual((r["text"], r["duration"], r["language"], r["model"]), ("giga heard 2.0 s", 2.0, "ru", "giga"))
        self.assertEqual(r["segments"], [{"id": 0, "start": 0.0, "end": 2.0, "text": "giga heard 2.0 s"}])
        self.assertIs(s.transcribe(wav, "ru-RU"), r)                    # the same audio and model: kept
        self.assertEqual(len(Fake.calls), 1)
        s.transcribe(wav, "en")                                         # another model: recognized again
        self.assertEqual(len(Fake.calls), 2)
        self.assertEqual((s.totals["recordings"], s.totals["cached"]), (2, 1))

    def test_long_is_cut_at_pauses(self):
        s = speech()
        r = s.transcribe(tone(30.0, 8000), None)
        self.assertEqual(Fake.calls[0][:2], ("para", "segments"))
        self.assertEqual(r["text"], "first half second half")
        self.assertEqual([x["end"] for x in r["segments"]], [15.0, 30.0])
        s = speech(vad=False)
        s.transcribe(tone(30.0, 8000), None)
        self.assertEqual(Fake.calls[0][1], "recognize")

    def test_too_long(self):
        with self.assertRaises(speech_api.SpeechError):
            speech(max_seconds=1).transcribe(tone(2.0), None)

    def test_backend_failure_is_unavailable(self):
        s = speech()
        with mock.patch.object(Fake, "recognize", side_effect=RuntimeError("bad model file")):
            with self.assertRaises(speech_api.SpeechUnavailable):
                s.transcribe(tone(1.0), None)
        self.assertEqual(s.totals["failed"], 1)

    def test_missing_onnx_asr(self):
        b = speech_api.OnnxAsr({"model": "gigaam-v3-e2e-rnnt"}, 4)
        with mock.patch.dict("sys.modules", {"onnx_asr": None}):
            with self.assertRaises(speech_api.SpeechUnavailable) as e:
                b.load()
        self.assertIn("requirements-speech.txt", str(e.exception))


class Shapes(unittest.TestCase):
    RESULT = {"text": "hello there", "language": "en", "duration": 3.25, "model": "m",
              "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": "hello"},
                           {"id": 1, "start": 1.5, "end": 3725.25, "text": "there"}]}

    def test_formats(self):
        self.assertEqual(speech_api.response(self.RESULT, "json")[1]["text"], "hello there")
        self.assertEqual(speech_api.response(self.RESULT, "text"), ("text/plain; charset=utf-8", "hello there\n"))
        v = speech_api.response(self.RESULT, "verbose_json")[1]
        self.assertEqual((v["task"], v["language"], v["duration"], len(v["segments"])), ("transcribe", "en", 3.25, 2))
        self.assertEqual(speech_api.response(self.RESULT, "srt")[1],
                         "1\n00:00:00,000 --> 00:00:01,500\nhello\n\n2\n00:00:01,500 --> 01:02:05,250\nthere\n")
        self.assertEqual(speech_api.response(self.RESULT, "vtt")[1],
                         "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello\n\n00:00:01.500 --> 01:02:05.250\nthere\n")

    def test_multipart(self):
        audio = b"RIFF\r\n\r\n--x\r\nbinary\n\0"
        body, ctype = form({"model": "whisper-1", "language": "ru"}, audio)
        got = speech_api.multipart(body, ctype)
        self.assertEqual((got["model"], got["language"], got["file"]), ("whisper-1", "ru", ("a.wav", audio)))
        job = speech_api.parse_request(got)
        self.assertEqual((job["audio"], job["response_format"]), (audio, "json"))
        for bad in ({"model": "x"}, {**got, "response_format": "mp3"}):
            with self.assertRaises(speech_api.SpeechError):
                speech_api.parse_request(bad)
        with self.assertRaises(speech_api.SpeechError):
            speech_api.multipart(b"{}", "application/json")


class Conversation(unittest.TestCase):
    def test_audio_parts_become_transcripts(self):
        s = speech(chat_language="ru")
        b64 = base64.b64encode(tone(1.0)).decode()
        req = {"messages": [{"role": "system", "content": "be brief"},
                            {"role": "user", "content": [{"type": "text", "text": "what is said here?"},
                                                         {"type": "input_audio", "input_audio": {"data": b64,
                                                                                                 "format": "wav"}}]},
                            {"role": "user", "content": [{"type": "audio_url",
                                                          "audio_url": {"url": "data:audio/wav;base64," + b64}}]}]}
        before = json.dumps(req)
        out, n = speech_api.hear(req, s)
        self.assertEqual(n, 2)
        self.assertEqual(json.dumps(req), before)                       # the request given is not changed
        text = speech_api.transcript_text({"text": "giga heard 1.0 s"})
        self.assertEqual(out["messages"][1]["content"][1], {"type": "text", "text": text})
        self.assertEqual(out["messages"][2]["content"], [{"type": "text", "text": text}])
        self.assertEqual(len(Fake.calls), 1)                            # the same recording once
        msgs = openai_to_messages(out)[0]
        self.assertEqual(msgs[1]["content"], "what is said here?" + text)

    def test_responses_input(self):
        s = speech()
        b64 = base64.b64encode(tone(1.0)).decode()
        req = {"input": [{"role": "user", "content": [{"type": "input_audio",
                                                       "input_audio": {"data": b64, "format": "wav"}}]}]}
        out, n = speech_api.hear(req, s)
        self.assertEqual((n, out["input"][0]["content"][0]["type"]), (1, "text"))

    def test_refused(self):
        s = speech()
        for part, word in (({"type": "audio_url", "audio_url": {"url": "https://x/a.wav"}}, "fetch"),
                           ({"type": "input_audio", "input_audio": {"data": "%%%"}}, "base64"),
                           ({"type": "input_audio", "input_audio": {}}, "missing")):
            with self.subTest(part=part), self.assertRaises(speech_api.SpeechError) as e:
                speech_api.hear({"messages": [{"role": "user", "content": [part]}]}, s)
            self.assertIn(word, str(e.exception))

    def test_nothing_to_hear(self):
        req = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertIs(speech_api.hear(req, speech())[0], req)


def form(fields, audio, name="a.wav"):
    b = uuid.uuid4().hex
    out = b""
    for k, v in fields.items():
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    out += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            "Content-Type: audio/wav\r\n\r\n").encode() + audio + f"\r\n--{b}--\r\n".encode()
    return out, f"multipart/form-data; boundary={b}"


class OverHttp(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nok")
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.speech = speech(chat_language="ru")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, path, data, ctype="application/json"):
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read(), r.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read(), e.headers.get("Content-Type")

    def test_transcriptions(self):
        code, body, _ = self.call("/v1/audio/transcriptions", *form({"model": "whisper-1", "language": "ru"}, tone(2.0)))
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["text"], "giga heard 2.0 s")
        code, body, ctype = self.call("/v1/audio/transcriptions", *form({"response_format": "srt"}, tone(2.0)))
        self.assertEqual((code, ctype), (200, "application/x-subrip; charset=utf-8"))
        self.assertEqual(body.decode(), "1\n00:00:00,000 --> 00:00:02,000\npara heard 2.0 s\n")

    def test_transcription_errors(self):
        code, body, _ = self.call("/v1/audio/transcriptions", *form({}, b"not audio at all"))
        self.assertEqual(code, 400, body)
        code, body, _ = self.call("/v1/audio/transcriptions", b"{}")
        self.assertEqual(code, 400, body)
        code, body, _ = self.call("/v1/audio/translations", *form({}, tone(1.0)))
        self.assertEqual(code, 404, body)
        with mock.patch.object(Fake, "recognize", side_effect=speech_api.SpeechUnavailable("no model")):
            code, body, _ = self.call("/v1/audio/transcriptions", *form({}, tone(1.5)))
        self.assertEqual((code, json.loads(body)["error"]["code"]), (503, "speech_unavailable"))
        self.svc.speech = None
        code, body, _ = self.call("/v1/audio/transcriptions", *form({}, tone(1.0)))
        self.assertEqual((code, json.loads(body)["error"]["code"]), (404, "speech_not_set_up"))

    def chat(self, content, path="/v1/chat/completions"):
        key = "messages" if path == "/v1/chat/completions" else "input"
        return self.call(path, json.dumps({"model": "m", "max_tokens": 8, key: [{"role": "user",
                                                                                 "content": content}]}).encode())

    def prompt(self):
        return self.svc.tok.decode(self.engine.last_prompt)

    def test_chat_hears_the_audio(self):
        b64 = base64.b64encode(tone(1.0)).decode()
        code, body, _ = self.chat([{"type": "text", "text": "answer this"},
                                   {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}])
        self.assertEqual(code, 200, body)
        self.assertIn("answer this" + speech_api.transcript_text({"text": "giga heard 1.0 s"}), self.prompt())

    def test_responses_hears_the_audio(self):
        b64 = base64.b64encode(tone(1.0)).decode()
        code, body, _ = self.chat([{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}],
                                  "/v1/responses")
        self.assertEqual(code, 200, body)
        self.assertIn("giga heard 1.0 s", self.prompt())

    def test_bad_audio_in_chat_is_a_400(self):
        code, body, _ = self.chat([{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}])
        self.assertEqual(code, 400, body)
        code, body, _ = self.chat([{"type": "input_audio", "input_audio": {"data": "AAAA"}}], "/v1/responses")
        self.assertEqual(code, 400, body)
        self.assertEqual(json.loads(body)["error"]["type"], "invalid_request_error")

    def test_without_speech_nothing_changes(self):
        self.svc.speech = None
        b64 = base64.b64encode(tone(1.0)).decode()
        audio = {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
        code, body, _ = self.chat([{"type": "text", "text": "answer this"}, audio])
        self.assertEqual(code, 200, body)
        with_audio = self.prompt()
        self.chat([{"type": "text", "text": "answer this"}])
        self.assertEqual(with_audio, self.prompt())                      # left out, as before
        code, body, _ = self.chat([audio], "/v1/responses")
        self.assertEqual(code, 400, body)                               # refused, as before

    def test_status(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=30) as r:
            st = json.loads(r.read())
        self.assertEqual(st["speech_recognition"]["models"], {"ru": "giga", "default": "para"})
        with urllib.request.urlopen(self.base + "/health", timeout=30) as r:
            self.assertTrue(json.loads(r.read())["speech_recognition"])


if __name__ == "__main__":
    unittest.main()
