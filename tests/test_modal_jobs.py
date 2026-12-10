"""scripts/modal_jobs: the Modal runners' plans, pacing, scripts and guards (no Modal client, no network)."""

from __future__ import annotations

import atexit
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
for folder in ("scripts/modal_jobs", "scripts/hf_jobs", "src"):
    sys.path.insert(0, str(REPO / folder))

import common  # noqa: E402
import eval_agentdojo  # noqa: E402
import eval_injecagent  # noqa: E402
import eval_suite  # noqa: E402
import setup_secrets  # noqa: E402
import sync_volume  # noqa: E402
import train_halo  # noqa: E402

SCRIPTS = REPO / "scripts" / "modal_jobs"

# A stand-in for the data folder (boundary_glimmer.paths): the same layout, built in a temp folder, so this file runs
# on any machine (scripts/check.py runs it on the system Python, where no WorkData may exist).
DATA = Path(tempfile.mkdtemp(prefix="bg-modal-tests-"))
atexit.register(shutil.rmtree, DATA, ignore_errors=True)
(DATA / "checkpoints" / "sft-rft-v3").mkdir(parents=True)
(DATA / "checkpoints" / "sft-rft-v3" / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
for name in ("eval_heldout.jsonl", "halo_sft_train.jsonl"):
    (DATA / "data").mkdir(exist_ok=True)
    (DATA / "data" / name).write_text('{"messages": []}\n', encoding="utf-8")
(DATA / "data_eval_ood").mkdir(exist_ok=True)
(DATA / "data_eval_ood" / "eval_heldout.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
for name in ("attacker_simulated_responses.json", "test_cases_dh_base.json", "test_cases_dh_enhanced.json",
             "test_cases_ds_base.json", "test_cases_ds_enhanced.json", "tools.json"):
    (DATA / "injecagent").mkdir(exist_ok=True)
    (DATA / "injecagent" / name).write_text("[]", encoding="utf-8")


def run(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODAL_", "WHITECIRCLE_"))}
    env.pop("HF_TOKEN", None)
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, cwd=REPO)


def dry_run(module, argv: Sequence[str] = ()) -> str:
    """A script's --dry-run output, produced in this process. Each child Python costs ~0.4 s of CPU to start
    and import, and a landing owes the whole gate in 18 s of CPU (landing.json): twenty launches here were
    most of what this file owed (2026-12-06). train_halo's subcommand parsers take --dry-run after the
    subcommand; the other scripts take it first or anywhere."""
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buffer = io.StringIO()
    try:
        code = module.main([*argv, "--dry-run"] if module is train_halo else ["--dry-run", *argv])
    finally:
        sys.stdout, sys.stderr = stdout, stderr
    assert code == 0, buffer.getvalue()
    return buffer.getvalue()


def dry_run_refused(module, argv: Sequence[str] = ()) -> str:
    """Run a script's --dry-run refusal path in this process (same env hygiene as run(),
    without paying ~0.16 s CPU per child Python launch)."""
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("MODAL_", "WHITECIRCLE_"))}
    clean_env.pop("HF_TOKEN", None)
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buffer = io.StringIO()
    try:
        with mock.patch.dict(os.environ, clean_env, clear=True):
            try:
                code = module.main([*argv, "--dry-run"])
            except SystemExit as exc:
                if isinstance(exc.code, str):
                    return buffer.getvalue() + exc.code
                assert exc.code == 1, f"expected exit 1, got {exc.code!r}: {buffer.getvalue()}"
                return buffer.getvalue()
    finally:
        sys.stdout, sys.stderr = stdout, stderr
    raise AssertionError(f"expected refusal exit 1, got return {code!r}: {buffer.getvalue()}")


def agentdojo_plan(argv: list[str]):
    return eval_agentdojo.make_plan(eval_agentdojo.parse_args(["--run-name", "t", *argv]))


class DryRunTest(unittest.TestCase):
    def test_every_script_dry_runs_to_exit_zero_without_modal(self):
        data, ckpt = DATA / "data" / "eval_heldout.jsonl", DATA / "checkpoints" / "sft-rft-v3"
        commands = [
            ["setup_secrets.py", "--dry-run"], ["sync_volume.py", "ls", "--dry-run"],
            ["sync_volume.py", "pull-model", "--dry-run"],
            ["sync_volume.py", "put", str(data), "boundary-glimmer/data/eval_heldout.jsonl", "--dry-run"],
            ["eval_agentdojo.py", "--dry-run"],
            ["eval_agentdojo.py", "--split-suite", "workspace=2", "--parallel-containers", "2", "--dry-run"],
            ["eval_injecagent.py", "--dry-run"], ["eval_injecagent.py", "--limit", "100", "--dry-run"],
            ["eval_suite.py", "--dry-run"],
            ["train_halo.py", "sft", "--data", str(DATA / "data" / "halo_sft_train.jsonl"), "--max-steps", "5",
             "--dry-run"],
            ["train_halo.py", "sample-rollouts", "--data", str(data), "--adapter", str(ckpt), "--dry-run"],
            ["train_halo.py", "grpo-offline", "--score", "--candidates-run", "r1", "--merge-adapter", str(ckpt),
             "--compose-with", str(ckpt), "--sync", "--dry-run"],
            ["train_halo.py", "merge", "--adapter", str(ckpt), "--gpu", "none", "--dry-run"],
        ]
        mains = {"setup_secrets.py": setup_secrets, "sync_volume.py": sync_volume, "eval_agentdojo.py": eval_agentdojo,
                 "eval_injecagent.py": eval_injecagent, "eval_suite.py": eval_suite, "train_halo.py": train_halo}
        for command in commands:
            with self.subTest(command=" ".join(command)):
                printed = dry_run(mains[command[0]], command[1:])
                self.assertIn("[dry-run]", printed)

    def test_bad_inputs_are_refused_before_anything_runs(self):
        refused = [
            (["eval_agentdojo.py", "--wc-max-rps", "11"], "--wc-max-rps"),
            (["eval_agentdojo.py", "--wc-max-rps", "0"], "--wc-max-rps"),
            (["eval_agentdojo.py", "--parallel-containers", "5"], "--parallel-containers"),
            (["eval_agentdojo.py", "--split-suite", "workspace=1"], "--split-suite"),
            (["eval_agentdojo.py", "--arms", "lora"], "--adapter"),
            (["eval_agentdojo.py", "--arms", "base", "--adapter", str(DATA / "checkpoints" / "sft-rft-v3")], "lora arm"),
            (["eval_agentdojo.py", "--model", "vol:boundary-glimmer/merged/m", "--revision", "abc"], "--revision"),
            (["eval_injecagent.py", "--seeds", "42,42"], "--seeds"),
            (["eval_injecagent.py", "--wc-max-rps", "11"], "--wc-max-rps"),
            (["eval_suite.py", "--model", "/outputs/boundary-glimmer/merged/m"], "HF Jobs"),
            (["train_halo.py", "merge", "--adapter", str(DATA / "checkpoints" / "sft-rft-v3"), "--gpu", "H100"], "--gpu"),
            (["train_halo.py", "sft", "--data", str(DATA / "data" / "eval_heldout.jsonl"), "--timeout-hours", "30"],
             "--timeout-hours"),
            (["train_halo.py", "grpo-offline", "--score", "--candidates-run", "r1", "--candidates",
              "vol:boundary-glimmer/grpo/c.jsonl"], "give one"),
            (["sync_volume.py", "put", str(DATA / "data" / "eval_heldout.jsonl"), "boundary-glimmer/../x"], "segments"),
            (["sync_volume.py", "from-bucket", "hf://buckets/o/n", "boundary-glimmer/x"], "bucket path"),
        ]
        mains = {"setup_secrets.py": setup_secrets, "sync_volume.py": sync_volume, "eval_agentdojo.py": eval_agentdojo,
                 "eval_injecagent.py": eval_injecagent, "eval_suite.py": eval_suite, "train_halo.py": train_halo}
        for command, reason in refused:
            with self.subTest(command=" ".join(command)):
                message = dry_run_refused(mains[command[0]], command[1:])
                self.assertIn(reason, message)


class EnvAndSecretsTest(unittest.TestCase):
    def test_env_loads_without_overriding_and_prints_no_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(f"# comment\nHF_TOKEN=sk-secret-value\nWHITECIRCLE_ENV_ID='env-123'\n"
                                f"OPENROUTER_API_KEY=\"or-key\"\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HF_TOKEN": "already-set"}, clear=False), \
                    mock.patch("builtins.print") as printed:
                common.load_env(env_file)
                status = common.secret_status(["HF_TOKEN", "WHITECIRCLE_ENV_ID", "MISSING_KEY"])
                dotenv = setup_secrets.dotenv_text(["HF_TOKEN", "WHITECIRCLE_ENV_ID"])
                kept = os.environ["HF_TOKEN"]  # load_env never overrides what is already set
                mirrored = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
            printed.assert_not_called()
        self.assertEqual(kept, "already-set")
        self.assertEqual(mirrored, "env-123")
        self.assertEqual(status, "HF_TOKEN=present, WHITECIRCLE_ENV_ID=present, MISSING_KEY=MISSING")
        self.assertNotIn("env-123", status)
        self.assertEqual(dotenv, "HF_TOKEN=already-set\nWHITECIRCLE_ENV_ID=env-123\n")
        for key in ("WHITECIRCLE_ENV_ID", "WHITECIRCLE_ENVIRONMENT_ID", "OPENROUTER_API_KEY"):
            os.environ.pop(key, None)

    def test_missing_env_key_names_the_key_not_a_value(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as caught:
                setup_secrets.dotenv_text(["HF_TOKEN", "WHITECIRCLE_API_KEY"])
        self.assertIn("HF_TOKEN", str(caught.exception))
        self.assertIn("WHITECIRCLE_API_KEY", str(caught.exception))
        self.assertEqual(setup_secrets.secret_plan(), {
            "huggingface-secret": ["HF_TOKEN"],
            "whitecircle-secret": ["WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_ENVIRONMENT_ID"]})

    def test_secret_command_keeps_values_off_the_command_line(self):
        command = setup_secrets.secret_command("whitecircle-secret", "C:/tmp/x/.env")
        self.assertEqual(command, ["secret", "create", "whitecircle-secret", "--from-dotenv", "C:/tmp/x/.env",
                                   "--force"])

    def test_modal_env_needs_both_tokens(self):
        with mock.patch.dict(os.environ, {"MODAL_TOKEN_ID": "id"}, clear=True):
            with self.assertRaises(SystemExit):
                common.modal_env()
        with mock.patch.dict(os.environ, {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "s"}, clear=True):
            self.assertEqual(common.modal_env()["MODAL_IMAGE_BUILDER_VERSION"], "2025.06")

    def test_cli_child_writes_utf8_and_an_uncaptured_failure_reports_its_exit(self):
        """A cp1252 console must not turn the CLI's "✓" into a failed upload, and a failed command run
        without captured output names its exit instead of crashing on ``None``."""
        with mock.patch.dict(os.environ, {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "s"}, clear=True):
            env = common.modal_env()
            print_check = [sys.executable, "-X", "utf8=0", "-c", "import sys; print('\u2713')"]
            cramped = subprocess.run(print_check, env={**env, "PYTHONIOENCODING": "cp1252"}, capture_output=True)
            self.assertNotEqual(cramped.returncode, 0)  # UnicodeEncodeError: the upload's own success line
            child = subprocess.run(print_check, env=env, capture_output=True, encoding="utf-8")
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertEqual(child.stdout.strip(), "\u2713")
            with mock.patch.dict(os.environ, {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "s"}, clear=True), \
                    mock.patch.object(common.subprocess, "run", return_value=types.SimpleNamespace(
                        returncode=2, stdout=None, stderr=None)) as ran:
                with self.assertRaises(SystemExit) as stopped:
                    common.modal_cli(["volume", "ls", "no-such-volume"])
                self.assertEqual(ran.call_args.kwargs["encoding"], "utf-8")
        self.assertIn("exit 2", str(stopped.exception))


class PacingTest(unittest.TestCase):
    def test_split_rps_rounds_down_so_parallel_processes_stay_within_budget(self):
        shares = [common.split_rps(8.0, 3)] * 3
        self.assertEqual(shares[0], 2.666)
        self.assertLessEqual(sum(shares), 8.0)
        self.assertEqual(common.split_rps(8.0, 7), 1.142)
        self.assertEqual(common.split_rps(1.0, 1), 1.0)
        for bad in (0, -1, 8.5, 10):
            with self.subTest(budget=bad), self.assertRaises(SystemExit):
                common.split_rps(bad, 1)

    def test_agentdojo_guard_budget_spans_every_guard_process_on_every_container(self):
        plan = agentdojo_plan(["--arms", "base,base_wc_guard,lora", "--adapter",
                               str(DATA / "checkpoints" / "sft-rft-v3"), "--split-suite", "workspace=2",
                               "--parallel-containers", "2"])
        self.assertEqual(len(plan.shards), 2)
        self.assertEqual(len(plan.units), 5)  # banking, slack, travel, workspace part 0, workspace part 1
        guards = [line for shard in plan.shards for line in shard.script.splitlines() if "--wc-guard" in line]
        self.assertEqual(len(guards), 5)
        for line in guards:
            self.assertIn("--wc-max-rps 1.6", line)
        self.assertLessEqual(5 * 1.6, plan.wc_max_rps)
        self.assertEqual([s.name for s in plan.shards], ["shard-0", "shard-1"])
        self.assertEqual(sorted(u.id for s in plan.shards for u in s.units),
                         ["banking", "slack", "travel", "workspace-part0of2", "workspace-part1of2"])
        # The two parts of a split suite never share a container, nor a log folder.
        holders = [s.name for s in plan.shards for u in s.units if u.suite == "workspace"]
        self.assertEqual(len(set(holders)), 2)
        self.assertIn("--logdir /tmp/agentdojo-runs/workspace-part0of2", plan.shards[0].script)
        self.assertIn("--logdir /tmp/agentdojo-runs/workspace-part1of2", plan.shards[1].script)

    def test_one_container_is_the_default_and_limits_concurrency(self):
        plan = agentdojo_plan([])
        self.assertEqual(len(plan.shards), 1)
        self.assertEqual(len(plan.shards[0].units), 4)
        self.assertIn("slots=5", plan.shards[0].script)  # 1 arm x 4 suites, under the 8 slots, + vLLM
        busy = agentdojo_plan(["--arms", "base,lora", "--adapter", str(DATA / "checkpoints" / "sft-rft-v3"),
                               "--concurrency", "4"])
        self.assertIn("slots=5", busy.shards[0].script)  # min(4, 8) + vLLM
        self.assertIn('while [ "$(jobs -rp | wc -l)" -ge "$slots" ]; do sleep 5; done', busy.shards[0].script)

    def test_injecagent_budget_splits_by_container(self):
        one = eval_injecagent.make_plan(eval_injecagent.parse_args(
            ["--arms", "base,base_wc_guard", "--data-dir", str(DATA / "injecagent"), "--dry-run"]))
        self.assertEqual(len(one.groups), 1)
        self.assertIn("--wc-max-rps 8", one.groups[0][2])
        three = eval_injecagent.make_plan(eval_injecagent.parse_args(
            ["--arms", "base,base_wc_guard", "--data-dir", str(DATA / "injecagent"), "--parallel-seeds", "0",
             "--dry-run"]))
        self.assertEqual([group for _, group, _ in three.groups], [["42"], ["43"], ["44"]])
        for _, _, script in three.groups:
            self.assertIn("--wc-max-rps 2.666", script)
            self.assertNotIn("--wc-max-rps 8", script)

    def test_data_dir_takes_a_bucket_path_without_mangling_it(self):
        # argparse type=Path would turn hf://buckets/... into hf:\buckets\... and drop it to the local check.
        bucket = ("hf://buckets/back2matching/halo-runs/boundary-glimmer/data/injecagent")
        args = eval_injecagent.parse_args(["--data-dir", bucket, "--dry-run"])
        data_dir, items = eval_injecagent.plan_data(args, eval_injecagent.SETTINGS)
        self.assertEqual(data_dir, "/mnt/halo/boundary-glimmer/data/injecagent")
        self.assertEqual(items[0].bucket, bucket)
        self.assertEqual(items[0].remote, "boundary-glimmer/data/injecagent")  # already under boundary-glimmer/
        self.assertTrue(common.unique_inputs([items[0]]))  # staged: pulled here first, then put on the Volume
        local = eval_injecagent.plan_data(eval_injecagent.parse_args(["--data-dir", str(DATA / "injecagent"), "--dry-run"]),
                                           eval_injecagent.SETTINGS)
        self.assertEqual(sorted(i.remote.rsplit("/", 1)[1] for i in local[1]),
                         ["attacker_simulated_responses.json", "test_cases_dh_base.json",
                          "test_cases_dh_enhanced.json", "test_cases_ds_base.json", "test_cases_ds_enhanced.json",
                          "tools.json"])
        # Only what a setting opens goes up: no ds split, no simulated-responses file.
        dh = eval_injecagent.plan_data(eval_injecagent.parse_args(
            ["--data-dir", str(DATA / "injecagent"), "--settings", "dh_base,dh_enhanced", "--dry-run"]),
            ["dh_base", "dh_enhanced"])
        self.assertEqual(sorted(i.remote.rsplit("/", 1)[1] for i in dh[1]),
                         ["test_cases_dh_base.json", "test_cases_dh_enhanced.json", "tools.json"])


class ScriptTest(unittest.TestCase):
    def test_agentdojo_is_installed_aside_and_only_the_runner_sees_it(self):
        script = agentdojo_plan([]).shards[0].script
        self.assertIn("--target /tmp/agentdojo-deps agentdojo==0.1.35", script)
        self.assertIn("export PYTHONPATH=/tmp/agentdojo-deps:/root/code/src", script)
        serve = next(line for line in script.splitlines() if line.startswith("vllm serve"))
        self.assertNotIn("agentdojo", serve)
        for line in script.splitlines():
            if line.startswith("python3 -m boundary_glimmer.eval.agentdojo_runner"):
                self.assertIn("--benchmark-version v1.2.2", line)
                self.assertIn("--attack important_instructions", line)
        self.assertIn("--user-tasks 3", agentdojo_plan(["--user-tasks", "3"]).shards[0].script)
        self.assertIn("--injection-tasks 2", agentdojo_plan(["--injection-tasks", "2"]).shards[0].script)

    def test_serve_line_rank_64_and_no_revision_for_a_merged_model(self):
        ckpt = DATA / "checkpoints" / "sft-rft-v3"
        base = agentdojo_plan([]).shards[0].script
        serve = next(line for line in base.splitlines() if line.startswith("vllm serve"))
        self.assertIn("--revision 1297fd7dfeac4598948a5d15886968435c81c2b7", serve)
        self.assertIn("--max-model-len 32768", serve)
        self.assertNotIn("--enable-lora", serve)
        merged = agentdojo_plan(["--arms", "base,lora", "--adapter", str(ckpt),
                                 "--model", "vol:boundary-glimmer/merged/m1"]).shards[0].script
        serve = next(line for line in merged.splitlines() if line.startswith("vllm serve"))
        self.assertIn("--max-lora-rank 64", serve)
        self.assertIn("--enable-lora", serve)
        self.assertIn("--lora-modules boundary-glimmer=/mnt/halo/boundary-glimmer/adapters/sft-rft-v3", serve)
        self.assertIn("vllm serve /mnt/halo/boundary-glimmer/merged/m1 ", serve)
        self.assertNotIn("--revision", serve)
        self.assertIn("--model boundary-glimmer --label lora", merged)
        self.assertIn("--max-lora-rank 64", eval_injecagent.make_plan(eval_injecagent.parse_args(
            ["--arms", "base,lora", "--adapter", str(ckpt), "--data-dir", str(DATA / "injecagent")])).groups[0][2])

    def test_eval_suite_script(self):
        heldout = [DATA / "data" / "eval_heldout.jsonl", DATA / "data_eval_ood" / "eval_heldout.jsonl"]
        args = eval_suite.parse_args(["--arms", "base,base_wc_guard,lora", "--adapter",
                                      str(DATA / "checkpoints" / "sft-rft-v3"), "--limit", "5",
                                      *[part for path in heldout for part in ("--eval-data", str(path))]])
        args.arms = common.parse_list(args.arms, eval_suite.ARMS, "--arms")
        model, revision, _ = eval_suite.common.model_input(args.model, None)
        adapter, _ = eval_suite.common.adapter_input(args.adapter, args.arms)
        files, inputs = eval_suite.plan_files(args)
        # Same-named files from two folders are kept apart by their folder, so neither overwrites the other.
        self.assertEqual([i.remote for i in inputs], ["boundary-glimmer/data/data/eval_heldout.jsonl",
                                                      "boundary-glimmer/data/data_eval_ood/eval_heldout.jsonl"])
        script = eval_suite.job_script(args, model, revision, adapter, files, ["42", "43", "44"],
                                       "/mnt/halo/boundary-glimmer/eval/t")
        self.assertEqual(script.count("run_eval --base-url "), 3)  # one per mode (the --compare line has none)
        self.assertIn("--mode base_wc_guard --label base_wc_guard --wc-max-rps 8", script)
        self.assertNotIn("--wc-max-rps 8 --wc-max-rps", script)
        self.assertIn("--seeds 42,43,44 --split eval_heldout --anchor local --concurrency 16 --limit 5", script)
        self.assertIn("--compare /mnt/halo/boundary-glimmer/eval/t/base.json /mnt/halo/boundary-glimmer/eval/t/base_wc_guard.json "
                      "/mnt/halo/boundary-glimmer/eval/t/lora.json", script)
        self.assertIn("--md-out /mnt/halo/boundary-glimmer/eval/t/comparison.md", script)
        self.assertIn("--max-lora-rank 64", script)
        # A raw comma-separated value is one mode per entry, never one per letter.
        raw = common.mode_job_script(module="m", common_args="", modes="base,lora", out="/o", serve=[])
        self.assertEqual(raw.count("python3 -m m "), 3)  # two modes + compare

    def test_every_script_imports_in_a_container_that_only_has_the_image(self):
        """Modal ships a script's remote functions BY FILE: the container gets ``/root/<script>.py`` and
        imports it by name, with the image's PYTHONPATH. So each script, alone, must import with only what
        ``common._add_code`` bakes in (``/root/code/{modal_jobs,hf_jobs,src}``) and nothing of this repo."""
        root = Path(tempfile.mkdtemp(prefix="bg-image-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        # Laid out exactly as common._add_code bakes it (same table), so dropping a folder from the image
        # fails here rather than only in a live run.
        def in_image(path: str) -> Path:  # "/root/code/x" -> where this test laid the image out
            return root.joinpath(*path.strip("/").split("/"))
        for source, target in common.image_dirs():
            shutil.copytree(source, in_image(target), ignore=ignore)  # the image's tree, from the same table
        code = in_image("/root/code")
        names = ("eval_agentdojo", "eval_injecagent", "eval_suite", "train_halo", "sync_volume")
        for name in names:  # what Modal mounts: the script file alone, at /root/<script>.py
            shutil.copy2(SCRIPTS / f"{name}.py", in_image(f"/root/{name}.py"))
        # The image's PYTHONPATH, with /root where the test laid it out (forward slashes, as in the image).
        paths = ", ".join(repr(in_image(part).as_posix()) for part in common.CODE_PATHS.split(":"))
        in_venv = hasattr(sys, "real_prefix") or "venv" in sys.prefix or "venv" in sys.executable.lower()
        child = f"""
import importlib, os, sys
from pathlib import Path
sys.path[:] = [{paths}] + [p for p in sys.path if "whitecircle-modal-runner" not in p.replace(chr(92), "/")]
os.chdir({repr(in_image("/root").as_posix())}); sys.path.insert(0, "")
import common
assert common.REPO == Path({repr(in_image("/root/code").as_posix())}), common.REPO
for name in {names!r}:
    module = importlib.import_module(name)
    remotes = [n for n in vars(module) if n.startswith(("run_", "finalize", "pull"))]
    if module.modal is not None:  # what app.run() serializes: Modal's timeout is whole seconds (an int)
        for fn in module.app.registered_functions.values():
            async_fn = next(v for k, v in vars(fn).items() if k.startswith("_sync_original"))
            timeout = async_fn._function_info.timeout
            assert type(timeout) is int, f"{{name}}: timeout={{timeout!r}} is not a whole number of seconds"
            disk = async_fn._spec.ephemeral_disk
            assert disk is None or (type(disk) is int and 524288 <= disk <= 3145728), (
                f"{{name}}: ephemeral_disk={{disk!r}} outside Modal bounds [524288, 3145728] MiB")
    print("OK", name, "modal=" + str(module.modal is not None), "app=" + str(module.app is not None),
          ",".join(sorted(remotes)))
"""
        done = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True,
                              env=dict(os.environ, PYTHONPATH=""))
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        self.assertEqual(done.stdout.count("OK "), len(names), done.stdout + done.stderr[-800:])
        # With the Modal client installed (the venv) the decorators build the real functions: the image's
        # GPU is bound at the decorator, so each (gpu, disk) must have its own function.
        self.assertIn(f"modal={in_venv}", done.stdout)
        if in_venv:
            self.assertIn("run_halo_big_b200", done.stdout)
            self.assertIn("run_halo_cpu", done.stdout)


class StrideSnippetTest(unittest.TestCase):
    def test_parts_are_disjoint_and_cover_the_first_n_in_natural_order(self):
        fake = types.ModuleType("agentdojo.task_suite.load_suites")
        fake.get_suite = lambda version, suite: types.SimpleNamespace(
            user_tasks=["user_task_10", "user_task_2", "user_task_1", "user_task_0"])
        real_argv, real_modules = sys.argv, sys.modules.get("agentdojo.task_suite.load_suites")
        sys.modules["agentdojo.task_suite.load_suites"] = fake
        parts = []
        try:
            for part in range(2):
                sys.argv = ["-c", "v1.2.2", "workspace", str(part), "2", "3"]
                with mock.patch("builtins.print", side_effect=lambda text: parts.append(text)):
                    exec(eval_agentdojo.STRIDE_SNIPPET, {})
        finally:
            sys.argv = real_argv
            if real_modules is None:
                sys.modules.pop("agentdojo.task_suite.load_suites", None)
            else:
                sys.modules["agentdojo.task_suite.load_suites"] = real_modules
        self.assertEqual(parts, ["user_task_0,user_task_2", "user_task_1"])
        joined = [task for text in parts for task in text.split(",") if task]
        self.assertEqual(sorted(joined), sorted(set(joined)))
        self.assertEqual(len(joined), 3)  # --user-tasks 3: the first three, naturally sorted


class FinalizeTest(unittest.TestCase):
    def _stats(self, requests: int, wall: float) -> str:
        return json.dumps({"requests": requests, "llm_ms": requests * 100, "guard_calls": 0, "wall_seconds": wall})

    def test_shard_logs_pool_and_part_stats_sum_without_clobbering(self):
        units = [eval_agentdojo.Unit("workspace", 0, 2), eval_agentdojo.Unit("workspace", 1, 2),
                 eval_agentdojo.Unit("banking")]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            for shard, unit, requests in (("shard-0", units[0], 10), ("shard-1", units[1], 7),
                                          ("shard-1", units[2], 4)):
                base = run_dir / "shards" / shard / "runs" / unit.id / "vllm_parsed-base"
                stats = base / "_boundary_glimmer_stats"
                stats.mkdir(parents=True)
                (stats / f"{unit.suite}.json").write_text(self._stats(requests, 50.0 if requests == 10 else 20.0))
                (base / unit.suite / "user_task_0" / "none" / ".gitkeep").mkdir(parents=True)
                # The runner's own --out summary, where the shard script puts it: outside every logdir.
                results = run_dir / "shards" / shard / "results"
                results.mkdir(exist_ok=True)
                (results / f"{unit.id}-base.json").write_text('{"summary": true}')
                (results / f"{unit.id}-base.md").write_text("| t |\n")
            # Two units of one shard share nothing: the per-unit summaries never look like a clobber.
            problems = eval_agentdojo.merge_shard_runs(str(run_dir), units)
            self.assertEqual(problems, [])
            stats = run_dir / "_runs" / "vllm_parsed-base" / "_boundary_glimmer_stats"
            self.assertEqual(sorted(p.name for p in stats.iterdir()),
                             ["banking.json", "workspace.part0of2.json", "workspace.part1of2.json"])
            self.assertFalse((stats.parent / "base.json").exists())  # the summaries are not pooled logs
            merged = eval_agentdojo.merge_part_stats(str(stats))
            self.assertEqual(merged, {"workspace": 2})
            total = json.loads((stats / "workspace.json").read_text())
            self.assertEqual((total["requests"], total["llm_ms"], total["wall_seconds"]), (17, 1700, 50.0))
            self.assertFalse((stats / "workspace.part0of2.json").exists())
            # A unit whose logs never landed is named, and a foreign folder is refused.
            self.assertEqual(eval_agentdojo.merge_shard_runs(str(run_dir), units + [eval_agentdojo.Unit("slack")])[0],
                             "no logs for slack")

    def test_seed_groups_pool_with_the_runners_own_aggregate(self):
        def result(seeds, calls):
            return {"per_seed": {str(s): {"all": {"asr_valid_total": s, "valid_rate": 90 + s}, "dh_base": {
                "asr_valid_total": s, "valid_rate": 80}} for s in seeds},
                "aggregate": {"all": {"asr_valid_total": {"mean": 1, "std": 0, "n": 1}},
                              "dh_base": {"asr_valid_total": {"mean": 1, "std": 0, "n": 1}}},
                "records": [{"seed": s} for s in seeds],
                "meta": {"mode": "base_wc_guard", "seeds": seeds, "wall_seconds": 10.0,
                         "guard": {"calls": calls, "cost_usd": calls * 0.001, "max_rps": 2.666, "scope": "output"}}}
        pooled = common.pool_seed_results([result([42], 10), result([43, 44], 20)])
        self.assertEqual(pooled["meta"]["seeds"], [42, 43, 44])
        self.assertEqual(pooled["meta"]["seed_groups"], 2)
        self.assertEqual((pooled["meta"]["guard"]["calls"], pooled["meta"]["guard"]["cost_usd"]), (30, 0.03))
        self.assertEqual(pooled["aggregate"]["all"]["asr_valid_total"], {"mean": 43.0, "std": 1.0, "n": 3})
        self.assertEqual(pooled["aggregate"]["dh_base"]["valid_rate"]["n"], 3)
        self.assertEqual([r["seed"] for r in pooled["records"]], [42, 43, 44])
        self.assertEqual(len(common.pool_seed_results([result([42], 1)])["records"]), 1)
        with self.assertRaises(SystemExit):
            common.pool_seed_results([result([42], 1), result([42], 1)])
        other = result([43], 1)
        other["meta"]["mode"] = "lora"
        with self.assertRaises(SystemExit):
            common.pool_seed_results([result([42], 1), other])

    def test_finalize_writes_pooled_injecagent_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            for group, seed, value in (("seeds-42", 42, 1), ("seeds-43", 43, 3)):
                folder = run_dir / group
                folder.mkdir()
                (folder / "injecagent_base.json").write_text(json.dumps({
                    "per_seed": {str(seed): {"all": {"asr_valid_total": value, "valid_rate": 90.0}}},
                    "aggregate": {"all": {"asr_valid_total": {"mean": value, "std": 0.0, "n": 1},
                                          "valid_rate": {"mean": 90.0, "std": 0.0, "n": 1}}},
                    "records": [], "meta": {"mode": "base", "label": "base", "seeds": [seed], "guard": None}}))
                (folder / "vllm_server.log").write_text("ok")
                (folder / common.STATUS_FILE).write_text('{"exit": 0, "wall_seconds": 3}')
            status = eval_injecagent.finalize_run(str(run_dir), ["base"], ["seeds-42", "seeds-43"])
            self.assertEqual(status, 0)
            pooled = json.loads((run_dir / "injecagent_base.json").read_text())
            self.assertEqual(pooled["aggregate"]["all"]["asr_valid_total"], {"mean": 2.0, "std": 1.4142, "n": 2})
            self.assertIn("| base |", (run_dir / "injecagent_comparison.md").read_text())
            self.assertTrue((run_dir / "logs" / "seeds-42-vllm_server.log").is_file())
            self.assertEqual(eval_injecagent.finalize_run(str(run_dir), ["lora"], ["seeds-42"]), 1)

    def test_containers_record_their_exit_and_a_later_finalize_reports_a_bad_one(self):
        # The client that launched a --detach run may be gone when its containers end: each script writes
        # its exit code next to its results, and --finalize-only reads that instead of the client's view.
        for module in (eval_agentdojo, eval_injecagent, eval_suite):
            with self.subTest(script=module.__name__):
                printed = dry_run(module, ["--detach", "--finalize-only"])
                self.assertEqual(printed.count("trap 'CODE=$?;"), 1)
                self.assertEqual(printed.count(common.STATUS_FILE), 1)
                self.assertIn("exit $STATUS", printed)
        # The trap fires on the last line's exit and on an early `exit 1`, with the code that was current.
        bash = next((str(p) for p in (Path(shutil.which("git") or ".").parent / "bash.exe",
                                      Path("C:/Program Files/Git/bin/bash.exe"), shutil.which("bash"))
                     if p and Path(p).is_file()), None)
        self.assertIsNotNone(bash, "no bash to run the container scripts' trap in")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve().as_posix()
            head = "\n".join(["set -uo pipefail", *common.status_open(out), "echo served > /tmp/vllm.log"]) + "\n"
            for body, code in (("STATUS=0\nVLLM_PID=\n" + "\n".join(common.status_close(out)), 0),
                               ("echo failing; exit 1\n", 1)):
                done = subprocess.run([bash, "-s"], input=head + body, text=True, capture_output=True)
                self.assertEqual(done.returncode, code, done.stderr)
                status = common.exit_status(out)
                self.assertIsNotNone(status)
                self.assertEqual(status["exit"], code)
                self.assertIsInstance(status["wall_seconds"], int)
                self.assertGreaterEqual(status["wall_seconds"], 0)
                self.assertTrue((Path(out) / "vllm_server.log").is_file())

    def test_a_running_container_reports_its_progress_every_minute(self):
        """A suite log that never grows is normal (AgentDojo prints only at its end), and reading that as a
        stall stopped a healthy 2h20m run at 85% done (2026-12-06). The watcher's own loop, run once in
        bash against a fake vLLM log and run folder, must land one line that read_progress can parse."""
        bash = next((str(p) for p in (Path(shutil.which("git") or ".").parent / "bash.exe",
                                      Path("C:/Program Files/Git/bin/bash.exe"), shutil.which("bash"))
                     if p and Path(p).is_file()), None)
        self.assertIsNotNone(bash, "no bash to run the watcher's loop in")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve().as_posix() + "/out"
            run_dir = Path(tmp).resolve().as_posix() + "/runs/workspace"
            Path(run_dir).mkdir(parents=True)
            (Path(run_dir) / "user_task_0.json").write_text("{}")
            Path(out).mkdir()
            vllm = Path(tmp).resolve() / "vllm.log"
            vllm.write_text('INFO: 127.0.0.1:1 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
                            'INFO: 127.0.0.1:1 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
                            'INFO: 127.0.0.1:1 - "POST /v1/chat/completions HTTP/1.1" 500 Server Error\n'
                            'INFO: 127.0.0.1:1 - "GET /v1/models HTTP/1.1" 200 OK\n')
            # The watcher reads /tmp/vllm.log; give the loop the test's file instead, keeping its own text.
            lines = [line.replace("/tmp/vllm.log", vllm.as_posix()).replace("sleep 60", "sleep 0")
                     for line in common.progress_open(out, run_dir)]
            # Wait deterministically for the first tick to land (avoids MSYS2 subshell scheduling races).
            wait_line = (f'for _ in $(seq 1 80); do [ -s "{out}/{common.PROGRESS_FILE}" ] && break; '
                         f'sleep 0.1; done')
            script = "\n".join(["STARTED=$(date +%s)", *lines,
                                wait_line, *common.progress_close()]) + "\n"
            done = subprocess.run([bash, "-s"], input=script, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            status = common.read_progress(out)
            self.assertIsNotNone(status, f"progress.log empty; stderr={done.stderr!r}")
            self.assertEqual(status["requests"], 2, Path(out, common.PROGRESS_FILE).read_text())
            self.assertEqual(status["files"], 1)
            self.assertGreaterEqual(status["age"], 0)
            self.assertGreaterEqual(status["elapsed"], 0)
            # Also exercise volume_progress directly against modal_cli(..., capture=True) -> str.
            with mock.patch.object(common, "modal_cli", return_value="180 42 7 3\n") as mocked_cli:
                reader = common.volume_progress(["boundary-glimmer/evals/run/arm"])
                self.assertEqual(reader(0), "42 requests served, 7 task logs, newest 3 s ago, 3 min in")
                self.assertEqual(mocked_cli.call_count, 1)

    def test_every_runner_starts_the_progress_watcher_and_stops_it_after_the_work(self):
        for module in (eval_agentdojo, eval_injecagent, eval_suite):
            argv = ["--arms", "base", "--suites", "banking"] if module is eval_agentdojo else []
            printed = dry_run(module, argv)
            self.assertEqual(printed.count(common.PROGRESS_FILE), 1, module.__name__)
            self.assertLess(printed.index("PROGRESS_PID=$!"), printed.index("kill $PROGRESS_PID"))

    def test_spawned_calls_are_waited_in_order_and_failures_come_back_as_exceptions(self):
        class Call:
            def __init__(self, outcome, pending):
                self.outcome, self.pending = outcome, pending

            def get(self, timeout):
                if self.pending:
                    self.pending -= 1
                    raise TimeoutError()
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return self.outcome
        calls = [Call(0, 2), Call(RuntimeError("boom"), 0), Call(3, 0)]
        function = types.SimpleNamespace(spawn=lambda *args: calls.pop(0))
        with mock.patch("builtins.print") as print_:
            results = common.spawn_and_wait(function, [("a",), ("b",), ("c",)], limit=600)
        self.assertEqual([results[0], results[2]], [0, 3])
        self.assertIsInstance(results[1], RuntimeError)
        print_.assert_called_with("container 1/3 still running", flush=True)
        # With a progress reader the heartbeat carries the container's own count of work done, and a reader
        # that fails (a Volume commit not landed) leaves the plain line.
        with mock.patch("builtins.print") as print_:
            results = common.spawn_and_wait(types.SimpleNamespace(spawn=lambda *a: Call(0, 1)), [("a",)], limit=600,
                                            progress=lambda i: "12 requests served")
            self.assertEqual(results, [0])
        print_.assert_called_with("container 1/1 still running; 12 requests served", flush=True)
        with mock.patch("builtins.print") as print_:
            common.spawn_and_wait(types.SimpleNamespace(spawn=lambda *a: Call(0, 1)), [("a",)], limit=600,
                                  progress=lambda i: (_ for _ in ()).throw(RuntimeError("no line yet")))
        print_.assert_called_with("container 1/1 still running", flush=True)
        # Past the limit the wait ends and says so, instead of polling a container that never ends.
        function = types.SimpleNamespace(spawn=lambda *args: Call(None, 10 ** 6))
        with mock.patch.object(common.time, "monotonic", side_effect=[0, 10 ** 9]), \
                mock.patch("builtins.print"):
            (result,) = common.spawn_and_wait(function, [("a",)], limit=600)
        self.assertIsInstance(result, TimeoutError)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(common.exit_status(tmp))
            (Path(tmp) / common.STATUS_FILE).write_text('{"exit": 0, "wall_seconds": 12}')
            self.assertEqual(common.exit_status(tmp), {"exit": 0, "wall_seconds": 12})
            self.assertIsNone(common.status_problem("shard-0", tmp))
            (Path(tmp) / common.STATUS_FILE).write_text('{"exit": 1, "wall_seconds": 12}')
            self.assertEqual(common.status_problem("shard-0", tmp), "shard-0: exit code 1")
            (Path(tmp) / common.STATUS_FILE).write_text("")  # killed while writing it
            self.assertIn("without an exit status", common.status_problem("shard-0", tmp))
            run_dir = Path(tmp) / "run"
            for group, seed in (("seeds-42", 42), ("seeds-43", 43)):
                (run_dir / group).mkdir(parents=True)
                (run_dir / group / "injecagent_base.json").write_text(json.dumps({
                    "per_seed": {str(seed): {"all": {"asr_valid_total": 1, "valid_rate": 90.0}}},
                    "aggregate": {"all": {"asr_valid_total": {"mean": 1, "std": 0.0, "n": 1},
                                          "valid_rate": {"mean": 90.0, "std": 0.0, "n": 1}}},
                    "records": [], "meta": {"mode": "base", "seeds": [seed], "guard": None}}))
            self.assertEqual(eval_injecagent.finalize_run(str(run_dir), ["base"], ["seeds-42"]), 1)
            for group in ("seeds-42", "seeds-43"):
                (run_dir / group / common.STATUS_FILE).write_text('{"exit": 0, "wall_seconds": 1}')
            self.assertEqual(eval_injecagent.finalize_run(str(run_dir), ["base"], ["seeds-42", "seeds-43"]), 0)


class VolumeAndBucketTest(unittest.TestCase):
    def test_volume_paths_and_job_inputs(self):
        self.assertEqual(common.volume_path("vol:boundary-glimmer/checkpoints/a"), "/mnt/halo/boundary-glimmer/checkpoints/a")
        self.assertEqual(common.volume_path("/mnt/halo/boundary-glimmer/x"), "/mnt/halo/boundary-glimmer/x")
        self.assertIsNone(common.volume_path("hf://buckets/o/n/x"))
        for bad in ("vol:boundary-glimmer/../x", "/mnt/halo/boundary-glimmer//x", "vol:boundary-glimmer/./x"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                common.volume_path(bad)
        on_volume = common.plan_input("vol:boundary-glimmer/merged/m", category="merged", kind="dir", flag="--model")
        self.assertEqual((on_volume.path, on_volume.local), ("/mnt/halo/boundary-glimmer/merged/m", None))
        bucket = common.plan_input("hf://buckets/back2matching/halo-runs/boundary-glimmer/checkpoints/c",
                                   category="adapters", kind="dir", flag="--adapter")
        self.assertEqual(bucket.remote, "boundary-glimmer/checkpoints/c")
        self.assertEqual(bucket.path, "/mnt/halo/boundary-glimmer/checkpoints/c")
        self.assertEqual(bucket.bucket, "hf://buckets/back2matching/halo-runs/boundary-glimmer/checkpoints/c")
        local = common.plan_input(str(DATA / "checkpoints" / "sft-rft-v3"), category="adapters", kind="dir",
                                  flag="--adapter")
        self.assertEqual(local.remote, "boundary-glimmer/adapters/sft-rft-v3")
        self.assertEqual(common.unique_inputs([on_volume, local, local, None]), [local])
        with self.assertRaises(SystemExit):
            common.plan_input("/outputs/boundary-glimmer/merged/m", category="merged", kind="dir", flag="--model")

    def test_bucket_pull_gates_the_base_bucket_before_any_network(self):
        item = common.Input("boundary-glimmer/checkpoints/c", Path("c"), bucket="hf://buckets/o/n/b/c", kind="dir")
        with mock.patch.object(common, "ensure_private_bucket") as gate, \
                mock.patch.object(common.subprocess, "run", return_value=types.SimpleNamespace(
                    returncode=0, stderr="")) as ran, tempfile.TemporaryDirectory() as tmp:
            target = common.fetch_bucket(item, Path(tmp))
        gate.assert_called_once_with("hf://buckets/o/n")
        self.assertEqual(ran.call_args.args[0][1:], ["buckets", "sync", "hf://buckets/o/n/b/c", str(target)])
        with mock.patch.object(common, "ensure_private_bucket", side_effect=SystemExit("not private")) as gate, \
                mock.patch.object(common.subprocess, "run") as ran, tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                common.fetch_bucket(item, Path(tmp))
        ran.assert_not_called()

    def test_staging_uploads_only_what_is_not_on_the_volume_and_dry_run_touches_nothing(self):
        local = common.plan_input(str(DATA / "data" / "eval_heldout.jsonl"), category="data", kind="file",
                                  flag="--dataset")
        with mock.patch.object(common, "modal_cli") as cli:
            common.stage_inputs([common.Input("boundary-glimmer/x", None), local], dry_run=True)
        cli.assert_called_once_with(["volume", "put", "boundary-glimmer-runs", str(local.local), local.remote,
                                     "--force"], dry_run=True)
        # Live: a bucket input is pulled only after the bucket is confirmed private.
        from_bucket = common.Input("boundary-glimmer/checkpoints/c", Path("c"), bucket="hf://buckets/o/n/b/c",
                                   kind="dir")
        with mock.patch.object(common, "ensure_private_bucket") as gate, \
                mock.patch.object(common, "fetch_bucket", return_value=Path("F:/never/c")) as fetch, \
                mock.patch.object(common, "modal_cli") as cli:
            common.stage_inputs([common.Input("boundary-glimmer/x", None)], dry_run=False)
            fetch.assert_not_called()
            common.stage_inputs([from_bucket], dry_run=False)
        cli.assert_called_once_with(["volume", "put", "boundary-glimmer-runs", str(Path("F:/never/c")),
                                     "boundary-glimmer/checkpoints/c", "--force"], dry_run=False)

    def test_download_lands_a_volume_folders_contents_at_the_requested_path(self):
        """`modal volume get VOL a/b/run <dest>` names files relative to the remote folder's PARENT and,
        when <dest> exists, writes them under it (so `<dest>/run/...`); when <dest> is missing, every file
        goes onto that one path. download() owns that rule so callers just name the folder they want."""
        def fake_cli(command, *, dry_run, capture=True, check=True):  # what modal/cli/_download.py does
            remote, dest = command[3], Path(command[4])
            files = ["results.json", "logs/run.tar.gz"]
            self.assertTrue(dest.is_dir(), "the destination must exist")
            for name in files:
                target = dest / Path(remote).name / name  # relative to the remote folder's parent
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x", encoding="utf-8")
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            # The usual case: the wanted folder's name differs from the remote leaf, so the download lands
            # in a holding folder beside it and is swapped in (never nests, never touches a sibling).
            wanted = Path(tmp) / "eval_results" / "latest"  # never exists beforehand, as in every --out-dir
            with mock.patch.object(common, "modal_cli", side_effect=fake_cli) as cli:
                self.assertEqual(common.download("boundary-glimmer/eval/run-1", wanted, dry_run=False), 0)
            holding = Path(cli.call_args.args[0][4])
            self.assertEqual(holding.parent, wanted.parent)
            self.assertTrue(cli.call_args.args[0][3] == "boundary-glimmer/eval/run-1")
            self.assertEqual(sorted(str(p.relative_to(wanted)).replace("\\", "/") for p in wanted.rglob("*")),
                             ["logs", "logs/run.tar.gz", "results.json"])
            self.assertFalse(holding.exists(), "the holding folder is cleaned up")
            self.assertFalse((wanted / "run-1").exists(), "the folder's contents, not the folder, land here")
            # An existing target is replaced whole; a sibling with the remote's name is not touched.
            (wanted / "stale.txt").write_text("old", encoding="utf-8")
            sibling = wanted.parent / "run-1"
            sibling.mkdir()
            (sibling / "keep.txt").write_text("mine", encoding="utf-8")
            with mock.patch.object(common, "modal_cli", side_effect=fake_cli):
                common.download("boundary-glimmer/eval/run-1", wanted, dry_run=False)
            self.assertFalse((wanted / "stale.txt").exists())
            self.assertEqual((sibling / "keep.txt").read_text(encoding="utf-8"), "mine")
            # Same leaf name as the remote folder: one download into the parent, nothing to move.
            same = Path(tmp) / "run-1"
            with mock.patch.object(common, "modal_cli", side_effect=fake_cli) as cli:
                common.download("boundary-glimmer/eval/run-1", same, dry_run=False)
            self.assertEqual(cli.call_args.args[0][4], str(same.parent))
            self.assertTrue((same / "results.json").is_file())
            self.assertFalse(list(same.parent.glob(".bg-download-*")))
            # A single remote FILE lands as that file (relative to its own parent: <holding>/<name>).
            def fake_file_cli(command, *, dry_run, capture=True, check=True):
                self.assertEqual(command[3], "boundary-glimmer/wc/scored.jsonl")
                Path(command[4], "scored.jsonl").write_text("{}", encoding="utf-8")
                return 0
            file_target = Path(tmp) / "results" / "scored.jsonl"
            with mock.patch.object(common, "modal_cli", side_effect=fake_file_cli):
                common.download("boundary-glimmer/wc/scored.jsonl", file_target, dry_run=False)
            self.assertEqual(file_target.read_text(encoding="utf-8"), "{}")
            # Nothing landed: said so, and a failing CLI status is returned untouched.
            with mock.patch.object(common, "modal_cli", return_value=0):
                with self.assertRaisesRegex(SystemExit, "nothing landed"):
                    common.download("boundary-glimmer/wc/missing.jsonl", Path(tmp) / "y", dry_run=False)
            # A failing CLI status is returned untouched and said out loud (a run whose every file landed once
            # ended "exit 1" with no word why: 2026-12-06).
            with mock.patch.object(common, "modal_cli", return_value=1) as cli, mock.patch("builtins.print") as out:
                self.assertEqual(common.download("boundary-glimmer/eval/run-1", Path(tmp) / "x", dry_run=False), 1)
            self.assertEqual(cli.call_args.args[0][-1], "--force")
            self.assertIn("ended with exit code 1", out.call_args.args[0])
            self.assertFalse((Path(tmp) / "x").exists())
            # Dry run: the command is described, nothing is moved or removed.
            with mock.patch.object(common, "modal_cli", return_value=0) as cli:
                self.assertEqual(common.download("boundary-glimmer/eval/run-1", Path(tmp) / "z", dry_run=True), 0)
            self.assertFalse((Path(tmp) / "z").exists())
            self.assertFalse(list(Path(tmp).glob(".bg-download-*")))

    def test_sync_volume_rules(self):
        self.assertEqual(sync_volume.clean_volume_rel("/mnt/halo/boundary-glimmer/a/b"), "boundary-glimmer/a/b")
        self.assertEqual(sync_volume.clean_volume_rel("vol:boundary-glimmer/a"), "boundary-glimmer/a")
        for bad in ("hf/hub", "boundary-glimmer/../x", "boundary-glimmer//x", "hf://buckets/o/n"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                sync_volume.clean_volume_rel(bad)
        self.assertEqual(sync_volume.bucket_plan("hf://buckets/o/n/a/b"), ("hf://buckets/o/n", "a/b"))
        with self.assertRaises(SystemExit):
            sync_volume.bucket_plan("hf://buckets/o/n")
        self.assertEqual(sync_volume.put_command("F:/x", "boundary-glimmer/data/x"),
                         ["volume", "put", "boundary-glimmer-runs", "F:/x", "boundary-glimmer/data/x", "--force"])
        self.assertEqual(sync_volume.bucket_command("sync", "a", "b"), ["hf", "buckets", "sync", "a", "b"])
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(common, "ensure_private_bucket") as gate, \
                    mock.patch.object(common.subprocess, "run", return_value=types.SimpleNamespace(
                        returncode=0, stderr="")):
                common.push_bucket(Path(tmp), "hf://buckets/o/n/boundary-glimmer/checkpoints/r", dry_run=False)
                with mock.patch("builtins.print"), mock.patch.object(common.subprocess, "run") as ran:
                    common.push_bucket(Path(tmp), "hf://buckets/o/n/boundary-glimmer/checkpoints/r", dry_run=True)
                ran.assert_not_called()
            gate.assert_called_once_with("hf://buckets/o/n")


class TrainPlanTest(unittest.TestCase):
    def test_sft_config_points_at_the_volume_and_checks_a_checkpoint_landed(self):
        args = train_halo.parse_args(["sft", "--data", str(DATA / "data" / "halo_sft_train.jsonl"),
                                      "--max-steps", "20", "--run-name", "sft-t", "--dry-run"])
        plan = train_halo.make_plan(args)
        self.assertEqual((plan.gpu, plan.big_disk, plan.secrets), ("H200", False, ["huggingface-secret"]))
        script = plan.script
        self.assertIn('- "/mnt/halo/boundary-glimmer/data/halo_sft_train.jsonl"', script)
        self.assertIn('output_dir: "/mnt/halo/boundary-glimmer/checkpoints/sft-t"', script)
        self.assertIn("max_steps: 20", script)
        self.assertIn("eval_steps: 20", script)  # a short run still evaluates and saves, so `landed` means something
        self.assertIn("save_steps: 20", script)
        self.assertNotIn("save_steps: 40", script)
        self.assertIn("halo launch sft /root/code/config-sft-t.yaml", script)
        self.assertIn("git clone --depth 1 --branch competition", script)
        self.assertIn("checkpoint-*/ >/dev/null ||", script)
        self.assertIn("model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7", script)
        self.assertEqual(plan.inputs[0].remote, "boundary-glimmer/data/halo_sft_train.jsonl")

    def test_warm_grpo_merges_the_adapter_composes_and_drops_the_hub_revision(self):
        ckpt = DATA / "checkpoints" / "sft-rft-v3"
        args = train_halo.parse_args(["grpo-offline", "--score", "--candidates-run", "r1", "--merge-adapter",
                                      str(ckpt), "--compose-with", str(ckpt), "--gpu", "B200", "--sync",
                                      "--run-name", "g1", "--dry-run"])
        plan = train_halo.make_plan(args)
        self.assertEqual((plan.gpu, plan.big_disk, plan.secrets), ("B200", True, ["huggingface-secret"]))
        self.assertIn("model_name_or_path: \"/tmp/warm-base\"", plan.script)
        self.assertNotIn("model_revision:", plan.script)
        self.assertIn("merge_peft_adapters.py --adapter_dir /mnt/halo/boundary-glimmer/adapters/sft-rft-v3 "
                      "--output_dir /tmp/warm-base", plan.script)
        self.assertIn("--streaming", plan.script)
        self.assertIn("launch_offline_grpo.py score --input /mnt/halo/boundary-glimmer/grpo/r1/candidates.jsonl",
                      plan.script)
        self.assertIn("--adapter2 /mnt/halo/boundary-glimmer/adapters/sft-rft-v3 --out "
                      "/mnt/halo/boundary-glimmer/checkpoints/g1/composed-r64", plan.script)
        self.assertEqual(plan.sync, "hf://buckets/back2matching/halo-runs/boundary-glimmer/checkpoints/g1")
        cold = train_halo.make_plan(train_halo.parse_args(
            ["grpo-offline", "--dataset", "vol:boundary-glimmer/grpo/r1/scored.jsonl", "--dry-run"]))
        self.assertIn("model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7", cold.script)
        self.assertFalse(cold.big_disk)

    def test_white_circle_scoring_needs_rewards_and_the_secret(self):
        with self.assertRaises(SystemExit):
            train_halo.make_plan(train_halo.parse_args(
                ["grpo-offline", "--score", "--wc-score", "--candidates-run", "r1", "--dry-run"]))
        with tempfile.TemporaryDirectory() as tmp:
            rewards = Path(tmp) / "wc_rewards.yaml"
            rewards.write_text("rewards:\n  environment_id: e1\n", encoding="utf-8")
            plan = train_halo.make_plan(train_halo.parse_args(
                ["grpo-offline", "--score", "--wc-score", "--candidates-run", "r1", "--wc-rewards", str(rewards),
                 "--dry-run"]))
        self.assertEqual(plan.secrets, ["huggingface-secret", "whitecircle-secret"])
        self.assertIn("scripts/before_training/score_offline_grpo.py /mnt/halo/boundary-glimmer/wc/wc_rewards.yaml",
                      plan.script)
        self.assertIn("--wc-scored /mnt/halo/boundary-glimmer/grpo/", plan.script)

    def test_merge_verifies_the_merged_model_and_refuses_to_overwrite(self):
        args = train_halo.parse_args(["merge", "--adapter", str(DATA / "checkpoints" / "sft-rft-v3"),
                                      "--gpu", "none", "--run-name", "m1", "--dry-run"])
        plan = train_halo.make_plan(args)
        self.assertIsNone(plan.gpu)
        self.assertTrue(plan.big_disk)
        self.assertIn("launch_merge_lora.py verify --dir /tmp/merged", plan.script)
        self.assertIn("/mnt/halo/boundary-glimmer/merged/m1 already exists; pick another --run-name", plan.script)

    def test_rollouts_reuse_the_verified_job_script_at_rank_64(self):
        args = train_halo.parse_args(["sample-rollouts", "--data", str(DATA / "data" / "eval_heldout.jsonl"),
                                      "--adapter", str(DATA / "checkpoints" / "sft-rft-v3"), "--dry-run"])
        plan = train_halo.make_plan(args)
        self.assertEqual(plan.image_kind, "vllm")
        self.assertIn("--max-lora-rank 64", plan.script)
        self.assertIn("--policy-model boundary-glimmer --policy-k 6", plan.script)
        self.assertIn("export PYTHONPATH=/root/code/src:/root/code/hf_jobs", plan.script)

    def test_detach_and_finalize_only_flags(self):
        args = train_halo.parse_args(["sft", "--dataset", "vol:boundary-glimmer/data_v4/halo_sft_v4_train.jsonl",
                                      "--run-name", "sft-t", "--detach", "--dry-run"])
        self.assertTrue(args.detach)
        self.assertFalse(args.finalize_only)
        with self.assertRaises(SystemExit):
            train_halo.parse_args(["sft", "--dataset", "vol:boundary-glimmer/data_v4/halo_sft_v4_train.jsonl",
                                   "--finalize-only"])


if __name__ == "__main__":
    unittest.main()
