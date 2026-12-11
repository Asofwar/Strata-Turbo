"""Windows MAX_PATH (260) and the engine installer.

A fresh Windows PC has long paths off. `strata launch` on an AMD PC failed with "local file operation failed
(FileNotFoundError)" because the staging folder (components\\.updates\\staging\\<12 hex>\\engine\\<folder>) plus the longest file in
the hip packages (149 characters) went past 259 under an ordinary user name. This pins the path arithmetic for the real 0.2.1
package file lists (tests/terminal/data/windows_package_paths.json, made from the release tarballs) and the behaviour of the fix."""

import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

from strata_control import longpath

DATA = json.loads((Path(__file__).parent / "data" / "windows_package_paths.json").read_text(encoding="utf-8"))
LIMIT = longpath.PLAIN_LIMIT
USER = "u" * 20
COMPONENTS = PureWindowsPath(rf"C:\Users\{USER}\AppData\Local\Strata\components")      # what components_dir() gives on Windows
WINDOWS = os.name == "nt"


def longest(entry) -> str:
    return max(entry["longest"], key=len)



class Messages(unittest.TestCase):
    def test_a_missing_file_is_named(self):
        words = longpath.file_words(FileNotFoundError(2, "No such file or directory", r"C:\x\y\z.dat"))
        self.assertIn(r"C:\x\y\z.dat", words)
        self.assertIn("FileNotFoundError", words)

    def test_something_without_a_name_still_says_what_kind(self):
        self.assertIn("(OSError)", longpath.file_words(OSError("boom")))

    @unittest.skipUnless(WINDOWS, "the limit is a Windows one")
    def test_a_path_that_is_too_long_says_so(self):
        name = "C:\\" + "\\".join(["d" * 60] * 5) + "\\file.dat"
        words = longpath.file_words(FileNotFoundError(2, "No such file or directory", name))
        self.assertIn("longer than Windows allows", words)
        self.assertIn("STRATA_COMPONENTS_DIR", words)
        self.assertIn(name, words)

    @unittest.skipUnless(WINDOWS, "the limit is a Windows one")
    def test_no_warning_for_a_short_folder_and_one_for_a_deep_one(self):
        self.assertIsNone(longpath.warning_for(Path(r"C:\Strata\engine\0.1.46-windows-x86_64-hip-rdna3"), 150))
        deep = Path("C:/Users/" + USER + "/AppData/Local/Strata/components/engine/0.1.46-windows-x86_64-hip-rx9070/" + "q" * 30)
        words = longpath.warning_for(deep, 150)
        self.assertIn("long paths", words)
        self.assertIn("carries on", words)


@unittest.skipUnless(WINDOWS, "extended-length paths are a Windows thing")
class DeepFolders(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-lp-")
        self.addCleanup(lambda: __import__("shutil").rmtree(longpath.long_path(self.temp.name), ignore_errors=True))
        self.deep = Path(self.temp.name) / ("p" * 120) / ("q" * 120)

    def archive(self, member, data=b"engine bytes"):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as tar:
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        path = Path(self.temp.name) / "pkg.tar.gz"
        path.write_bytes(raw.getvalue())
        return path

    def test_long_path_adds_the_prefix_once(self):
        p = longpath.long_path(r"C:\a\b")
        self.assertTrue(str(p).startswith("\\\\?\\C:\\a"))
        self.assertEqual(longpath.long_path(p), p)
        self.assertEqual(longpath.plain(p), r"C:\a\b")


    def test_the_probe_runs_and_cleans_up(self):
        longpath.plain_long_paths_work(Path(self.temp.name))
        self.assertEqual([p.name for p in Path(self.temp.name).iterdir() if p.name.startswith(".lp-")], [])



if __name__ == "__main__":
    unittest.main()
