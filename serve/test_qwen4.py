"""Qwen4 protocol and UTF-8. STRATA_QWEN4_TOKENIZER can point to a prepared tokenizer/."""
import codecs
import json
import os
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve import frontend, responses, server
from tools.strata_tokenizer import BYTE_CHARMAP, BYTE_TO_UNICODE, Tokenizer

QUESTION = "Привет, ёж! 🦔"
ANSWER = "Съешь ещё этих мягких французских булок. Ёж 🦔"
# Minimal template exercising the Qwen4 effort header and HF generation spans without a model download.
TEMPLATE = """{# <function={function-name}> #}
<|im_start|>system
Reasoning effort is set to {{ reasoning_effort|default('high') if enable_thinking|default(true) else 'off' }}.<|im_end|>
{% for message in messages %}<|im_start|>{{ message.role }}
{% generation %}{{ message.content }}{% endgeneration %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
<think>{% if not enable_thinking|default(true) %}</think>{% endif %}{% endif %}"""


class Tokenization(unittest.TestCase):
    def test_byte_alphabet_and_combining_marks(self):
        data = bytes(range(256))
        self.assertEqual(codecs.charmap_decode(data, "strict", BYTE_CHARMAP)[0], "".join(BYTE_TO_UNICODE[i] for i in data))
        tok = Tokenizer([BYTE_TO_UNICODE[i] for i in data], [], pre="qwen4")
        for text in ("е\u0308ж и и\u0306", "Ёж и й", "№ 1 — ₽, ї, є, ў, ө, ъ, ы", "“слово” 🦔\nМосква"):
            self.assertEqual(tok.encode(text), list(text.encode("utf-8")))
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_stream_holds_incomplete_utf8(self):
        for tok in (server.ByteTokenizer(), Tokenizer([BYTE_TO_UNICODE[i] for i in range(256)], [], pre="qwen4")):
            detok = server.Detokenizer(tok)
            self.assertEqual("".join(detok.push(i) for i in tok.encode(ANSWER)), ANSWER)
            self.assertFalse(detok.pending())

    def test_pack_respects_qwen4_whole_pieces_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            tokens = [BYTE_TO_UNICODE[i] for i in range(256)] + ["ab", "".join(BYTE_TO_UNICODE[b] for b in "ёж".encode())]
            (path / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}), encoding="utf-8")
            (path / "merges.txt").write_text("a b", encoding="utf-8")
            (path / "token_type.json").write_text(json.dumps([1] * len(tokens)), encoding="utf-8")
            self.assertEqual(Tokenizer.from_pack(path).encode("ёж"), list("ёж".encode()))
            (path / "tokenizer.json").write_text('{"pre": "qwen4"}', encoding="utf-8")
            tok = Tokenizer.from_pack(path)
            self.assertEqual(tok.encode("ёж"), [257])
            self.assertEqual(tok.decode(tok.encode(QUESTION)), QUESTION)

    def test_effort_maps_are_independent(self):
        self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        for word, level in (("medium", "high"), ("high", "high"), ("low", "low"), ("max", "xhigh")):
            expected = {"reasoning_effort": level}
            req = {"messages": [], "chat_template_kwargs": {"reasoning_effort": word}}
            self.assertEqual(frontend.openai_to_messages(req, qwen4=True)[2], expected)
            self.assertEqual(responses.template_kwargs({"reasoning": {"effort": word}}, {}, qwen4=True), expected)
        req = {"messages": [], "thinking": {"type": "enabled", "budget_tokens": 4096}}
        self.assertEqual(frontend.anthropic_to_messages(req, qwen4=True)[2], {"reasoning_effort": "high"})
        self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "xhigh"})


class RussianAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("STRATA_QWEN4_TOKENIZER"):
            path = Path(os.environ["STRATA_QWEN4_TOKENIZER"])
            cls.tok = Tokenizer.from_pack(path)
        else:
            tmp = tempfile.TemporaryDirectory()
            cls.addClassCleanup(tmp.cleanup)
            path = Path(tmp.name)
            (path / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
            cls.tok = server.ByteTokenizer()
        cls.engine = server.MockEngine(cls.tok, "Думаю.</think>" + ANSWER)
        cls.svc = server.Service(cls.engine, cls.tok, frontend.ChatTemplate(path / "chat_template.jinja"))
        cls.httpd = server.serve(cls.svc, port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def post(self, path, **body):
        payload = {"model": "qwen4", "max_tokens": 256, **body}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_port}/v1/{path}",
                                     data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.read().decode("utf-8")

    def test_streaming_and_history(self):
        messages = [{"role": "user", "content": "Добрый день"}, {"role": "assistant", "content": "Здравствуйте"},
                    {"role": "user", "content": QUESTION}]
        result = self.post("chat/completions", messages=messages, reasoning_effort="medium", stream=True)
        events = [json.loads(line[6:]) for line in result.splitlines() if line.startswith("data: {")]
        deltas = [event["choices"][0]["delta"] for event in events if event["choices"]]
        self.assertEqual("".join(delta.get("content") or "" for delta in deltas), ANSWER)
        prompt = self.tok.decode(self.engine.last_prompt)
        for piece in ("Reasoning effort is set to high.", QUESTION, "Здравствуйте"):
            self.assertIn(piece, prompt)

    def test_anthropic_and_count(self):
        req = {"messages": [{"role": "user", "content": QUESTION}], "output_config": {"effort": "medium"}}
        count = json.loads(self.post("messages/count_tokens", **req))
        result = json.loads(self.post("messages", **req))
        self.assertEqual(count["input_tokens"], len(self.engine.last_prompt))
        self.assertEqual(result["content"][-1]["text"], ANSWER)

    def test_responses(self):
        result = json.loads(self.post("responses", input=QUESTION, reasoning={"effort": "high"}))
        self.assertIn("Reasoning effort is set to high.", self.tok.decode(self.engine.last_prompt))
        self.assertEqual(result["output"][-1]["content"][0]["text"], ANSWER)


if __name__ == "__main__":
    unittest.main()
