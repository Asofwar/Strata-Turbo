"""The Terminal tells people the app's version (0.2.1), and its README no longer contradicts itself."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import strata_cli

ROOT = Path(__file__).resolve().parents[2]


class ProductVersion(unittest.TestCase):

    def test_dash_dash_version_leads_with_it_and_keeps_the_build_number(self):
        out = subprocess.run([sys.executable, str(ROOT / "strata.py"), "--version"], capture_output=True, text=True, check=True).stdout
        self.assertTrue(out.startswith(f"strata {strata_cli.PRODUCT_VERSION} (build {strata_cli.version()};"), out)
        self.assertIn(sys.executable, out)                                  # the packaging smoke test reads the interpreter back from this line

    def test_the_build_number_stays_numeric_for_the_engine_compatibility_checks(self):
        self.assertRegex(strata_cli.version(), r"^[0-9]+(\.[0-9]+)+$")



if __name__ == "__main__":
    unittest.main()
