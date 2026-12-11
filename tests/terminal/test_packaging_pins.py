"""The launchers prefer the bundled runtime (python\\ beside START-HERE.bat)."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Launchers(unittest.TestCase):
    def test_wrappers_prefer_the_bundled_runtime(self):
        cmd = (ROOT / "bin" / "strata.cmd").read_text(encoding="utf-8")
        ps1 = (ROOT / "bin" / "strata.ps1").read_text(encoding="utf-8")
        sh = (ROOT / "bin" / "strata").read_text(encoding="utf-8")
        self.assertLess(cmd.index("python\\python.exe"), cmd.index("py -3"))
        self.assertLess(ps1.index("python\\python.exe"), ps1.index("'py', '-3'"))
        self.assertLess(sh.index("python/bin/python3"), sh.index("command -v python3"))
        for text in (cmd, ps1, sh):
            self.assertIn("PYTHONNOUSERSITE", text)

    def test_start_here_setup_and_update_use_it(self):
        bat = (ROOT / "START-HERE.bat").read_text(encoding="utf-8")
        self.assertLess(bat.index('if exist "python\\python.exe" goto bundled'), bat.index("call :findpy"))
        self.assertIn("START-HERE.bat", (ROOT / "SETUP.bat").read_text(encoding="utf-8"))
        self.assertIn("START-HERE.bat", (ROOT / "UPDATE.bat").read_text(encoding="utf-8"))
        sh = (ROOT / "setup.sh").read_text(encoding="utf-8")
        self.assertLess(sh.index("exec python/bin/python3"), sh.index("if [ ! -x .venv/bin/python ]"))
        self.assertIn("setup.sh", (ROOT / "update.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
