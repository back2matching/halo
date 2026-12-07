"""paths: the data folder comes from the env var, then the pointer file, then a cache folder, never from a
path written into the code; and no tracked file outside the frozen eval/Modal code names this PC's folders."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boundary_glimmer import paths  # noqa: E402

# Owned by the eval and training members while their jobs run (Ops Wave 5 brief); they move to paths later.
NOT_YET = ("scripts/modal_jobs/", "src/boundary_glimmer/eval/", "docs/", "tests/test_modal_jobs.py")
LOCAL_PATH = re.compile(r"F:[/\\]+Work|C:[/\\]+Users[/\\]+PC", re.IGNORECASE)


class WorkdataDirTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.pointer = self.tmp / "home"
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_env_var_wins_over_pointer(self) -> None:
        self.pointer.write_text("/from/pointer\n", encoding="utf-8")
        got = paths.workdata_dir({"BOUNDARY_GLIMMER_HOME": "/from/env"}, self.pointer)
        self.assertEqual(got, Path("/from/env"))

    def test_pointer_when_no_env_var(self) -> None:
        self.pointer.write_text("  /from/pointer  \nignored\n", encoding="utf-8")
        self.assertEqual(paths.workdata_dir({}, self.pointer), Path("/from/pointer"))

    def test_fallback_is_a_cache_folder_outside_the_repo(self) -> None:
        for env in ({}, {"BOUNDARY_GLIMMER_HOME": "   "}):
            got = paths.workdata_dir(env, self.tmp / "missing")
            self.assertEqual(got.name, "boundary-glimmer")
            self.assertNotIn(ROOT.resolve(), got.resolve().parents)
            self.assertIn(got.parent.parent, (Path.home(), Path(tempfile.gettempdir()).parent))

    def test_empty_pointer_falls_back(self) -> None:
        self.pointer.write_text("\n", encoding="utf-8")
        self.assertEqual(paths.workdata_dir({}, self.pointer).name, "boundary-glimmer")

    def test_env_file(self) -> None:
        self.assertEqual(paths.env_file({"BOUNDARY_GLIMMER_ENV": "/k/.env"}, self.pointer), Path("/k/.env"))
        self.assertEqual(paths.env_file({"BOUNDARY_GLIMMER_HOME": "/w"}, self.pointer), Path("/w/.env"))


class NoLocalPathsTest(unittest.TestCase):
    def test_tracked_code_names_no_local_folder(self) -> None:
        done = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", "*.py", "*.sh", "*.yaml", "*.yml"],
                              capture_output=True, text=True, timeout=20)
        if done.returncode:
            self.skipTest("not a Git checkout")
        hits = []
        for name in done.stdout.splitlines():
            if name.startswith(NOT_YET) or not (ROOT / name).is_file():
                continue
            for number, line in enumerate((ROOT / name).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if LOCAL_PATH.search(line):
                    hits.append(f"{name}:{number}")
        self.assertEqual(hits, [], "use boundary_glimmer.paths (BOUNDARY_GLIMMER_HOME) instead")


if __name__ == "__main__":
    unittest.main()
