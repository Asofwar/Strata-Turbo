"""Qwen4 setup with no network or GPU. Run with python -m unittest tools.test_setup_qwen4."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup
from tools import qwen4_setup as q4
from tools.test_setup_golden import card, install


class Qwen4Install(unittest.TestCase):
    def setup_model(self, *args, family="qwen4-abl", vram=16, configs=(), ram=31.9, arch="120", driver="580.97"):
        def runtime(root, tk, download, drop):
            return root / f"cuda{tk}", root / "tools"

        def prep(tools, gguf, pack, digest, run):
            self.source = gguf
            self.digest = digest
            (pack / "mtp-rt").mkdir(parents=True)

        gpu = card(0, "NVIDIA GeForce RTX 5080", vram, arch)
        gpu["driver"] = driver
        patches = [mock.patch.object(q4, "runtime", runtime), mock.patch.object(q4, "prepare", prep),
                   mock.patch.object(setup, "engine_step", side_effect=AssertionError("wrong engine"))]
        return install(ram, [gpu], ["--family", family, "--no-start", *args], extra=patches, configs=configs)

    def test_sc117_cyrillic_default_and_own_engine(self):
        rc, out, cfg, _ = self.setup_model()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.source.name, q4.ABL_FILE.format(q="IQ2_S"))
        self.assertEqual(self.digest, q4.PINS[q4.SC117][self.source.name][1])
        self.assertEqual(cfg["arch"], q4.ARCH)
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-abliterated-iq2_s")
        self.assertIn("engine-qwen4/cuda13", cfg["exe"])
        self.assertEqual(cfg["draft_vocab"], "cyrillic")
        self.assertFalse(setup.own_path_config(cfg))  # a folder, refreshed on start
        self.assertNotIn("vision", cfg)
        args = cfg["args"]
        def value(key):
            return args[args.index(key) + 1]
        self.assertEqual(value("--kv"), "int8")
        self.assertIn("--kv-grow", args)
        self.assertEqual(value("--spec"), "3")
        self.assertEqual(value("--max-context"), "32768")
        self.assertEqual(value("--native"), value("--native-dense-gguf"))
        self.assertTrue(value("--native").endswith("/trunk40.gguf"))
        self.assertTrue(value("--ple-gguf").endswith("/" + q4.PLE))
        self.assertEqual(value("--mtp"), value("--pack") + "/mtp-rt")
        self.assertEqual(cfg["env"]["STRATA_SPEC_COST"], "1")
        with mock.patch.object(setup, "engine_runs_on", side_effect=AssertionError("generic engine probe")):
            self.assertIs(setup.ensure_engine_for([{"arch": "120"}], None, cfg, True), cfg)

    def test_choice_is_kept_and_can_be_overridden(self):
        saved = [("strata-qwen4abl-iq2_s.json", {"draft_vocab": "en", "args": [], "exe": "x"})]
        rc, out, cfg, _ = self.setup_model(configs=saved)
        self.assertEqual(rc, 0, out)
        self.assertEqual(cfg["draft_vocab"], "en")
        rc, out, cfg, _ = self.setup_model("--draft-vocab", "cyrillic", configs=saved)
        self.assertEqual(rc, 0, out)
        self.assertEqual(cfg["draft_vocab"], "cyrillic")

    def test_ista_is_separate_and_parallel_has_no_kv_grow(self):
        rc, out, cfg, _ = self.setup_model("--parallel", "2", "--vram-reserve-mib", "0", family="qwen4", vram=24)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.source.name, q4.FILE.format(q="IQ3_XXS"))
        self.assertEqual(cfg["parallel"], 2)
        self.assertNotIn("--kv-grow", cfg["args"])
        self.assertNotIn("STRATA_SPEC_COST", cfg.get("env", {}))
        self.assertEqual(cfg["args"].count("--vram-reserve-mib"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "0")

    def test_local_files_must_match_and_are_never_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / q4.ABL_FILE.format(q="IQ2_S")
            local.write_bytes(b"wrong")
            (Path(folder) / q4.PLE).touch()
            rc, out, _, _ = self.setup_model("--gguf-dir", folder)
            self.assertNotEqual(rc, 0)
            self.assertIn("does not match", out)
            self.assertEqual(local.read_bytes(), b"wrong")

    def test_model_pins_and_reinstall_identity(self):
        for family, repo in (("qwen4", q4.ISTA), ("qwen4-abl", q4.SC117)):
            fam = setup.OWN_PATH_FAMILIES[family]
            for model in ("IQ2_S", "IQ3_XXS"):
                name = fam["file"].format(q=model)
                self.assertEqual(setup.file_pin(fam["hf"] + name), q4.PINS[repo][name])
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / f'strata-{fam["tag"]}{model.lower()}.json'
                    args = ["--max-context", "65536", "--kv", "k8v4", "--vram-reserve-mib", "0"]
                    path.write_text(json.dumps({"arch": q4.ARCH, "args": args}))
                    choices = setup.choices_from_config(path)
                    self.assertEqual((choices["family"], choices["model"], choices["context"]), (family, model, 65536))
                    self.assertEqual((choices["kv"], choices["vram_reserve_mib"]), ("k8v4", 0))
        self.assertEqual(setup.file_pin(setup.hf(q4.ISTA) + "ngram/" + q4.PLE), q4.PINS[q4.ISTA][q4.PLE])

    def test_mtp_off_is_kept_until_explicitly_enabled(self):
        rc, out, cfg, _ = self.setup_model("--mtp", "off")
        self.assertEqual(rc, 0, out)
        self.assertFalse(cfg["mtp"])
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--spec-min-p", cfg["args"])
        saved = [("strata-qwen4abl-iq2_s.json", cfg)]
        self.assertNotIn("--mtp", self.setup_model(configs=saved)[2]["args"])
        self.assertIn("--mtp", self.setup_model("--mtp", "on", configs=saved)[2]["args"])

    def test_streaming_needs_room_and_honours_the_override(self):
        for ctx, mode, ram, expected in ((32768, "on", 31.9, False), (65536, "on", 31.9, True),
                                         (131072, "off", 31.9, False), (131072, "auto", 31.9, True),
                                         (131072, "auto", 23, False)):
            with self.subTest(ctx=ctx, mode=mode, ram=ram):
                rc, out, cfg, _ = self.setup_model("--context", str(ctx), "--kv-streaming", mode, ram=ram)
                self.assertEqual(rc, 0, out)
                args = cfg["args"]
                self.assertEqual("--kv-grow" in args, not expected)
                self.assertEqual(setup.flag_value(args, "--kv-resident"), "32768" if expected else None)

    def test_preflight_checks_model_driver_and_context(self):
        for args in (("--context", "0"), ("--context", str(q4.CONTEXT + 1)), ("--check", "--model", "Q2_0")):
            self.assertNotEqual(self.setup_model(*args)[0], 0)
        self.assertNotEqual(self.setup_model("--check", "--model", "IQ3_XXS", ram=23)[0], 0)
        self.assertEqual(self.setup_model("--check", "--model", "IQ2_S", ram=23)[0], 0)
        self.assertNotEqual(self.setup_model("--check", "--cuda", "13", arch="80")[0], 0)
        self.assertNotEqual(self.setup_model("--check", driver="570.20")[0], 0)
        self.assertEqual(self.setup_model(driver="578.20")[2]["cuda"], 12)
        self.assertEqual(self.setup_model(arch="80")[2]["cuda"], 12)
        self.assertEqual(q4.vram_reserve(16, windows=True), 1280)
        self.assertEqual(q4.vram_reserve(12, windows=True), 960)
        self.assertEqual(q4.vram_reserve(16, windows=False), 512)

    def test_missing_local_table_explains_the_required_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / q4.ABL_FILE.format(q="IQ2_S")).touch()
            rc, out, _, _ = self.setup_model("--gguf-dir", folder)
            self.assertNotEqual(rc, 0)
            self.assertIn(q4.PLE, out)

    def test_pack_resume_and_repair_only_the_damaged_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, calls = Path(tmp), []
            pack = folder / "русский путь"
            stages = {"qwen4_split_gguf.py": q4.TRUNK, "strata_tokenizer.py": q4.TOKENIZER,
                      "iq_pack.py": q4.DENSE, "qwen4_mtp_rt.py": q4.MTP}

            first_attempt = True

            def convert(cmd, env):
                nonlocal first_attempt
                script = Path(cmd[1]).name
                self.assertEqual(env["PYTHONUTF8"], "1")
                calls.append(script)
                if first_attempt and script == "iq_pack.py":
                    first_attempt = False
                    raise OSError("interrupted")
                for file in stages[script]:
                    (pack / file).parent.mkdir(parents=True, exist_ok=True)
                    (pack / file).write_bytes(b"test")

            def prepare(digest="A"):
                q4.prepare(folder, folder / "source.gguf", pack, digest, convert)

            with self.assertRaisesRegex(OSError, "interrupted"):
                prepare()
            prepare()
            self.assertEqual(calls, ["qwen4_split_gguf.py", "strata_tokenizer.py", "iq_pack.py",
                                     "iq_pack.py", "qwen4_mtp_rt.py"])
            data = (pack / "profile.bin").read_bytes()
            self.assertEqual(struct.unpack_from("<4s5I", data), (b"STRP", 1, 40, 256, 10240, 10240))
            self.assertEqual(len(data), 81944)
            for slot in (0, 39, 40, 10239):
                layer, expert = struct.unpack_from("<HH", data, 24 + 4 * slot)
                self.assertEqual((layer, expert), (slot % 40, slot // 40))
                self.assertEqual(struct.unpack_from("<i", data, 24 + 4 * (10240 + layer * 256 + expert))[0], slot)
            calls.clear()
            prepare()
            self.assertEqual(calls, [])
            (pack / "tokenizer/tokenizer.json").write_bytes(b"")
            prepare()
            self.assertEqual(calls, ["strata_tokenizer.py"])
            (pack / "index.txt").unlink()
            prepare()
            self.assertEqual(calls, ["strata_tokenizer.py", "iq_pack.py"])
            calls.clear()
            prepare("B")
            self.assertEqual(calls, list(stages))

    def test_windows_launcher_selects_utf8_before_using_a_cyrillic_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "Модели с пробелами"
            root.mkdir()
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", True):
                path = setup.write_run_script("qwen4abl-IQ2_S", root / "профиль.json", 8080)
                text = path.read_bytes().decode("utf-8")
                self.assertTrue(text.startswith('@echo off\r\nchcp 65001 >nul\r\nset "PYTHONUTF8=1"\r\n'))
                self.assertIn(f'"{root / "профиль.json"}"', text)
                self.assertLess(text.index("chcp 65001"), text.index("Модели"))
                existing = setup.write_run_script("cyber-tiel", root / "config.json", 8080)
                self.assertNotIn("chcp", existing.read_text(encoding="utf-8"))

    def test_runtime_needs_all_libraries_even_if_the_exe_is_there(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".verified").write_text("ok")
            (root / "strata").write_bytes(b"exe")
            manifest = {"files": [{"path": "libcublas.so.13", "bytes": 3}]}
            (root / "engine-component.json").write_text(json.dumps(manifest))
            for data, ready in ((b"", False), (b"lib", True)):
                (root / "libcublas.so.13").write_bytes(data)
                self.assertEqual(q4.package_ready(root, "ok", ["strata"], tools=False), ready)

    def test_corrupt_program_archive_is_refused_before_unpack(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(q4, "safe_extract") as extract:
            with self.assertRaises(q4.ComponentError):
                q4.install_package(Path(tmp), "v1", "engine.tar.gz", (3, "0" * 64),
                                   lambda url, path: path.write_bytes(b"bad"), setup.drop_archive)
            extract.assert_not_called()
            self.assertFalse((Path(tmp) / "engine.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
