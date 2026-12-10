"""serve/test_name_guard.py - local "name_guard": a tool call that uses a file name the user did not give, while the
user's last message names a file with the same extension, goes back to the model as a tool error instead of to the
client.

    python -m unittest serve.test_name_guard -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.frontend import ChatTemplate, ToolCall  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, last_user_text, name_guard_reason, serve  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {
    "type": "object", "properties": {"filePath": {"type": "string"}, "content": {"type": "string"}}}}}]
NL = chr(10)


def call(name):
    return NL.join(["<tool_call>", "<function=write>", "<parameter=filePath>", name, "</parameter>",
                    "<parameter=content>", "{}", "</parameter>", "</function>", "</tool_call>"])


class GuardEngine(MockEngine):
    """Writes report.json first; once a prompt carries the tool error, writes rapor.json."""

    def __init__(self, tok, insist=False):
        super().__init__(tok, "x", max_context=1 << 16)
        self.prompts, self.insist = [], insist

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        refused = "Error: not run" in self.tok.decode(ids)
        name = "report.json" if (self.insist or not refused) else "rapor.json"
        text = "Writing it.</think>" + NL + NL + call(name)
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class Reason(unittest.TestCase):
    USER = "Write the counts to rapor.json in this folder."
    PROMPT = ("<|im_start|>system" + NL + "you write files<|im_end|>" + NL + "<|im_start|>user" + NL + USER +
              "<|im_end|>" + NL + "<|im_start|>assistant" + NL)

    def why(self, name, args, user=None, prompt=None, seen=None):
        return name_guard_reason(ToolCall(name, args), self.USER if user is None else user,
                                 self.PROMPT if prompt is None else prompt, set() if seen is None else seen)

    def test_a_renamed_file_is_refused_once(self):
        seen = set()
        why = self.why("write", {"filePath": "D:/w/report.json", "content": "{}"}, seen=seen)
        self.assertIn("rapor.json", why)
        self.assertIn("report.json", why)
        self.assertIsNone(self.why("write", {"filePath": "report.json"}, seen=seen))

    def test_allowed_writes(self):
        for args in ({"filePath": "rapor.json"},          # the name asked for
                     {"filePath": "analyze.py"},          # another extension: a helper, not a rename
                     {"filePath": "notes"},               # no extension
                     {}):                                 # no path
            with self.subTest(args=args):
                self.assertIsNone(self.why("write", args))
        self.assertIsNone(self.why("read", {"filePath": "report.json"}))
        mentioned = self.PROMPT.replace("folder.", "folder (report.json exists).")
        self.assertIsNone(self.why("write", {"filePath": "report.json"}, prompt=mentioned))
        self.assertIsNone(self.why("write", {"filePath": "report.json"}, user="Count the errors."))

    def test_a_name_inside_a_script_or_command_counts_too(self):
        script = "import json" + NL + "json.dump(out, open('report.json', 'w'))" + NL
        self.assertIsNotNone(self.why("write", {"filePath": "analyze.py", "content": script}))
        self.assertIsNotNone(self.why("bash", {"command": "python a.py > report.json"}))
        win = "out = r'D:" + chr(92) + "w" + chr(92) + "bulklog" + chr(92) + "report.json'" + NL + "json.dump(r, open(out, 'w'))"
        self.assertIsNotNone(self.why("bash", {"command": "python -c " + repr(win)}))
        self.assertIsNotNone(self.why("write", {"filePath": "a.py", "content": "open('out/report.json', 'w')"}))
        self.assertIsNone(self.why("write", {"filePath": "analyze.py", "content": script.replace("report", "rapor")}))
        loop = 'for f in logs/*.log; do awk \'$2=="E"\' "$f" | wc -l; done | sort -k2,2nr | head'
        self.assertIsNone(self.why("bash", {"command": loop}))

    def test_the_users_last_own_message(self):
        msgs = [{"role": "user", "content": "Write rapor.json."},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "content": "app_07.log app_08.log"}]
        self.assertEqual(last_user_text(msgs), "Write rapor.json.")
        anthropic = [{"role": "user", "content": [{"type": "text", "text": "Write rapor.json."}]},
                     {"role": "user", "content": [{"type": "tool_result", "content": "app_07.log"}]}]
        self.assertEqual(last_user_text(anthropic), "Write rapor.json.")
        self.assertEqual(last_user_text([]), "")


class Served(unittest.TestCase):
    def start(self, guard, insist=False):
        tok = ByteTokenizer()
        engine = GuardEngine(tok, insist)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.name_guard = guard
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return engine, f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"

    @staticmethod
    def post(url, stream=False):
        body = {"model": "m", "max_tokens": 2000, "tools": TOOLS, "stream": stream,
                "messages": [{"role": "user", "content": "Write the counts to rapor.json."}]}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def names(self, guard, insist=False):
        engine, url = self.start(guard, insist)
        b = json.loads(self.post(url))
        return [json.loads(c["function"]["arguments"])["filePath"]
                for c in b["choices"][0]["message"].get("tool_calls") or []], engine

    def test_off_by_default(self):
        names, engine = self.names(False)
        self.assertEqual(names, ["report.json"])
        self.assertEqual(len(engine.prompts), 1)

    def test_the_refused_call_never_reaches_the_client(self):
        names, engine = self.names(True)
        self.assertEqual(names, ["rapor.json"])
        self.assertEqual(len(engine.prompts), 2)
        second = engine.tok.decode(engine.prompts[1])
        self.assertTrue(second.startswith(engine.tok.decode(engine.prompts[0])))   # continues what the engine holds
        self.assertIn("<tool_response>" + NL + "Error: not run. The task names the file rapor.json", second)

    def test_streamed_reply_carries_only_the_allowed_call(self):
        engine, url = self.start(True)
        raw = self.post(url, stream=True)
        args, names = {}, []
        for line in raw.splitlines():
            if not line.startswith("data: {"):
                continue
            for tc in (json.loads(line[6:])["choices"][0].get("delta") or {}).get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    names.append(fn["name"])
                args[tc["index"]] = args.get(tc["index"], "") + (fn.get("arguments") or "")
        self.assertEqual(names, ["write"])
        self.assertEqual([json.loads(v)["filePath"] for v in args.values()], ["rapor.json"])
        self.assertNotIn("report.json", raw)

    def test_a_model_that_insists_is_let_through(self):
        names, engine = self.names(True, insist=True)
        self.assertEqual(names, ["report.json"])
        self.assertEqual(len(engine.prompts), 2)


if __name__ == "__main__":
    unittest.main()
