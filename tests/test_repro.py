"""competition/repro.sh: parses, refuses a bad mode or an output folder inside the repo, and in its dry run
serves and scores the right thing (LoRA or base) with every output outside the repository."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "competition" / "repro.sh"
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")
# On Windows only Git Bash: the bash.exe on PATH there can be WSL's, which runs in another file system.
BASH = str(GIT_BASH) if os.name == "nt" and GIT_BASH.is_file() else (shutil.which("bash") if os.name != "nt" else None)


@unittest.skipUnless(BASH, "no bash")
class ReproScriptTest(unittest.TestCase):
    def run_script(self, *args: str, out: str | None = None) -> subprocess.CompletedProcess:
        env = {**os.environ, "BG_DRY_RUN": "1", "BOUNDARY_GLIMMER_OUT": out or self.out}
        return subprocess.run([BASH, SCRIPT.as_posix(), *args], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=60)

    def setUp(self) -> None:
        self.out = Path(tempfile.mkdtemp(prefix="repro-")).as_posix()
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_syntax(self) -> None:
        done = subprocess.run([BASH, "-n", SCRIPT.as_posix()], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_mode_is_required(self) -> None:
        for args in ((), ("serve",)):
            self.assertEqual(self.run_script(*args).returncode, 2)
        self.assertEqual(self.run_script("--help").returncode, 0)

    def test_lora_dry_run(self) -> None:
        done = self.run_script("lora", "--limit", "20", "--seeds", "42")
        self.assertEqual(done.returncode, 0, done.stderr)
        steps = [line for line in done.stdout.splitlines() if line.startswith("+ ")]
        self.assertEqual(len(steps), 4, done.stdout)  # data, adapter, serve, score
        data, adapter, serve, score = steps
        self.assertIn("back2matching/boundary-glimmer-data", data)
        self.assertIn("back2matching/boundary-glimmer-30b", adapter)
        self.assertIn("vllm serve meta-models/Muse-Glimmer-30B --revision", serve)
        self.assertIn("--lora-modules boundary-glimmer=", serve)
        self.assertIn("/adapter/adapters/grpo-wc-v3-r64", serve)
        self.assertRegex(score, r"python3? -m boundary_glimmer.eval.run_eval")
        self.assertIn("--mode lora --lora-name boundary-glimmer", score)
        self.assertEqual(score.count("--eval-file"), 2)
        self.assertTrue(score.endswith("--limit 20 --seeds 42"), score)
        self.assertIn("/results_lora.json", score)
        self.assertNotIn(ROOT.as_posix(), score.split("--out", 1)[1])

    def test_base_dry_run_serves_no_adapter(self) -> None:
        done = self.run_script("base", "--seeds", "42,43,44")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("--enable-lora", done.stdout)
        self.assertNotIn("boundary-glimmer-30b", done.stdout)
        self.assertIn("--mode base", done.stdout)

    def test_output_inside_repo_is_refused(self) -> None:
        inside = ROOT / "repro-out-must-not-exist"
        done = self.run_script("lora", out=inside.as_posix())
        self.assertEqual(done.returncode, 2)
        self.assertIn("inside the repository", done.stderr)
        self.assertFalse(inside.exists())


if __name__ == "__main__":
    unittest.main()
