"""competition/repro.sh: parses, refuses a bad mode or an output folder inside the repo, and in its dry run
serves and scores the right thing (LoRA or base) with every output outside the repository."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest  # ROOT.name, not ROOT.as_posix(): Git Bash on Windows prints /f/... for F:/...
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "competition" / "repro.sh"
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")
# On Windows only Git Bash: the bash.exe on PATH there can be WSL's, which runs in another file system.
BASH = str(GIT_BASH) if os.name == "nt" and GIT_BASH.is_file() else (shutil.which("bash") if os.name != "nt" else None)


@unittest.skipUnless(BASH, "no bash")
class ReproScriptTest(unittest.TestCase):
    def run_script(self, *args: str, out: str | None = None, **extra: str) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("BG_")}  # this shell's own BG_* stay out
        env.update(BG_DRY_RUN="1", BOUNDARY_GLIMMER_OUT=out or self.out, **extra)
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
        self.assertIn("back2matching/boundary-glimmer-training", data)
        self.assertIn("back2matching/boundary-glimmer-30b", adapter)
        self.assertIn("vllm serve meta-models/Muse-Glimmer-30B --revision", serve)
        # The flagship sits at the repo root: fetch only its two LoRA files, serve the folder itself.
        self.assertIn("adapter_config.json", adapter)
        self.assertIn("adapter_model.safetensors", adapter)
        self.assertIn("--max-lora-rank 64", serve)  # covers the r32 flagship and the r64 archive
        self.assertRegex(adapter, r"/adapter ''$")
        self.assertRegex(serve, r"--lora-modules boundary-glimmer=\S+/adapter$")
        self.assertNotIn("adapters/", serve)
        self.assertRegex(score, r"python3? -m boundary_glimmer.eval.run_eval")
        self.assertIn("--mode lora --lora-name boundary-glimmer", score)
        self.assertEqual(score.count("--eval-file"), 2)
        self.assertTrue(score.endswith("--limit 20 --seeds 42"), score)
        self.assertIn("/results_lora.json", score)
        self.assertNotIn(ROOT.name, score.split("--out", 1)[1])

    def test_archived_adapter_dir(self) -> None:
        for folder in ("adapters/grpo-wc-v3-r64", "adapters/grpo-wc-v3-r64/"):
            done = self.run_script("lora", BG_ADAPTER_DIR=folder)
            self.assertEqual(done.returncode, 0, done.stderr)
            steps = [line for line in done.stdout.splitlines() if line.startswith("+ ")]
            self.assertTrue(steps[1].endswith("/adapter adapters/grpo-wc-v3-r64"), steps[1])
            self.assertTrue(steps[2].endswith("/adapter/adapters/grpo-wc-v3-r64"), steps[2])

    def test_inline_python_parses(self) -> None:
        # Dry runs print the `python -c` snippets without running them; a syntax error would only show on a GPU.
        text = SCRIPT.read_text(encoding="utf-8")
        snippets = re.findall(r"-c '(.*?)'", text, flags=re.S)
        self.assertEqual(len(snippets), 3)
        for code in snippets:
            ast.parse(code)

    def test_injecagent_dry_run(self) -> None:
        for mode in ("lora", "base"):
            done = self.run_script("injecagent", mode, "--limit", "100", "--seeds", "42")
            self.assertEqual(done.returncode, 0, done.stderr)
            steps = [line for line in done.stdout.splitlines() if line.startswith("+ ")]
            self.assertEqual(len(steps), 4 if mode == "lora" else 3, done.stdout)
            data, score = steps[0], steps[-1]
            self.assertIn("raw.githubusercontent.com/uiuc-kang-lab/InjecAgent", data)
            self.assertIn(" f19c9f2c79a41046eb13c03c51a24c567a8ffa07 ", data)
            self.assertEqual(data.count(".json="), 6, data)  # tools, 4 settings, simulated responses
            self.assertNotIn("boundary-glimmer-training", done.stdout)  # the held-out sets are not fetched
            self.assertRegex(score, r"python3? -m boundary_glimmer.eval.injecagent ")
            self.assertIn(f"--mode {mode}", score)
            # The headline's seeds by default (the dry run prints shell-quoted, so the commas come out escaped).
            self.assertIn(r"/injecagent_data --seeds 42\,43\,44 --concurrency 32", score)
            self.assertIn(f"/injecagent_{mode}.json", score)
            self.assertTrue(score.endswith("--limit 100 --seeds 42"), score)
            self.assertNotIn(ROOT.name, score.split("--data-dir", 1)[1])
            self.assertEqual("--enable-lora" in done.stdout, mode == "lora")

    def test_injecagent_needs_a_mode(self) -> None:
        self.assertEqual(self.run_script("injecagent").returncode, 2)
        self.assertEqual(self.run_script("injecagent", "guard").returncode, 2)
        inside = ROOT / "repro-out-must-not-exist"
        done = self.run_script("injecagent", "lora", out=inside.as_posix())
        self.assertEqual(done.returncode, 2)
        self.assertFalse(inside.exists())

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


class PublicConfigTest(unittest.TestCase):
    """The public v5 recipe is the trained one with only its two paths changed, so a judge's run is ours."""

    def test_parity_with_the_trained_config(self) -> None:
        import yaml

        halo = ROOT / "configs" / "halo"
        trained = yaml.safe_load((halo / "offline_grpo_muse_glimmer_base_wc_v5.yaml").read_text(encoding="utf-8"))
        public_text = (halo / "offline_grpo_muse_glimmer_base_wc_v5_public.yaml").read_text(encoding="utf-8")
        public = yaml.safe_load(public_text)
        self.assertEqual(list(public), list(trained))  # same keys, same order: nothing Halo has not already accepted
        paths = {"dataset", "output_dir"}
        self.assertEqual({k: v for k, v in public.items() if k not in paths},
                         {k: v for k, v in trained.items() if k not in paths})
        self.assertEqual(trained["dataset"], ["/outputs/boundary-glimmer/data/v5_scored_wc.jsonl"])
        self.assertEqual(public["dataset"], ["back2matching/boundary-glimmer-training:v5_scored_wc"])
        # Halo reads "org/name[:config]" with no file suffix as a Hub dataset (halo/data/sources/paths.py).
        spec = public["dataset"][0]
        self.assertEqual(len(spec.split("/")), 2)
        self.assertFalse(any(part.startswith(".") for part in spec.split("/")))
        self.assertFalse(spec.endswith((".jsonl", ".json", ".parquet", ".arrow", ".csv")))
        self.assertEqual(public["output_dir"], "outputs/grpo-wc-base-v5")
        self.assertNotIn("/outputs/", public_text)

    def test_v6_parity_with_the_trained_config(self) -> None:
        """The flagship v6-PASD recipe: the QLoRA config it trained with, only its two paths changed."""
        import yaml

        halo = ROOT / "configs" / "halo"
        trained = yaml.safe_load((halo / "sft_muse_glimmer_pasd_v6_qlora80g.yaml").read_text(encoding="utf-8"))
        public_text = (halo / "sft_muse_glimmer_pasd_v6_qlora80g_public.yaml").read_text(encoding="utf-8")
        public = yaml.safe_load(public_text)
        self.assertEqual(list(public), list(trained))
        paths = {"dataset", "output_dir"}
        self.assertEqual({k: v for k, v in public.items() if k not in paths},
                         {k: v for k, v in trained.items() if k not in paths})
        self.assertEqual(trained["dataset"], ["/outputs/boundary-glimmer/data/halo_sft_v6_train.jsonl"])
        self.assertEqual(public["dataset"], ["back2matching/boundary-glimmer-training:v6_sft"])
        self.assertEqual(public["output_dir"], "outputs/sft-pasd-v6")
        self.assertNotIn("/outputs/", public_text)


class InjecAgentDownloadTest(unittest.TestCase):
    """The InjecAgent download snippet, run offline: it keeps a file whose sha256 matches and stops at one that
    does not, so a changed upstream file can never be scored as ours."""

    def run_snippet(self, served: dict[str, bytes], pairs: list[str], out: Path) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        code = next(c for c in re.findall(r"-c '(.*?)'", text, flags=re.S) if "InjecAgent" in c)
        urls = []

        def fake_urlopen(url: str, timeout: float = 0):
            urls.append(url)
            return io.BytesIO(served[url.rsplit("/", 1)[1]])

        with mock.patch("urllib.request.urlopen", fake_urlopen), mock.patch.object(sys, "argv", ["-c", "abc123", str(out), *pairs]), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "repro-injecagent", "exec"), {"__name__": "__main__"})
        self.assertTrue(all(u.startswith("https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/abc123/data/") for u in urls))

    def test_hashes_checked(self) -> None:
        good, bad = b'{"a": 1}', b'{"a": 2}'
        sha = hashlib.sha256(good).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "injecagent_data"
            self.run_snippet({"tools.json": good}, [f"tools.json={sha}"], out)
            self.assertEqual((out / "tools.json").read_bytes(), good)
            with self.assertRaises(SystemExit) as stop:
                self.run_snippet({"test_cases_dh_base.json": bad}, [f"test_cases_dh_base.json={sha}"], out)
            self.assertIn("sha256", str(stop.exception.code))
            self.assertFalse((out / "test_cases_dh_base.json").exists())


if __name__ == "__main__":
    unittest.main()
