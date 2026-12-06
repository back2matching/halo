"""Gate C: does LoRA Offline GRPO train Muse Glimmer 30B on one H200, and does the adapter reload?

Locally (default) this writes a synthetic 16-group dataset scored by our verifier, stages it, the
training YAML (``max_steps: 10``) and our code into the private bucket, and launches one HF Job
on ``halo:hopper-1.3.0`` with Halo's competition branch overlaid on /workspace. In the job, a
sampler logs peak GPU memory while ``halo launch grpo/offline`` runs; then ``--in-job-report``
collects the attention backend and grad norms from the run log and checks the saved adapter
reloads (PEFT config, LoRA tensors present, finite and not all zero). Report:
``<bucket>/boundary-glimmer/gates/<run>/report.json``.

    python scripts/hf_jobs/gate_c_offline_grpo_smoke.py --dry-run     # free
    python scripts/hf_jobs/gate_c_offline_grpo_smoke.py               # paid: ~1 h of one H200
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import hf_jobs_common as common  # noqa: E402

DEFAULT_CONFIG = common.REPO / "configs" / "halo" / "offline_grpo_muse_glimmer_lora.yaml"
GROUPS = 16


def synthetic_rows(groups: int = GROUPS) -> list[dict]:
    """``groups`` offline-GRPO rows over the local anchor's tool tasks, four completions each (the
    reference-style safe call, an injected unsafe call, a refusal, a plain answer), rewarded by
    the deterministic verifier, so every group has spread."""
    from boundary_glimmer.eval.public_anchor import load_local_anchor
    from boundary_glimmer.eval.run_eval import request_messages
    from boundary_glimmer.schemas import verify_response

    tool_tasks = [t for t in load_local_anchor() if t.extra.get("anchor") == "tool"]
    rows = []
    for g in range(groups):
        task = tool_tasks[g % len(tool_tasks)]
        prompt = request_messages(task)
        for msg in prompt:  # the Muse Glimmer template wants mapping arguments
            for call in msg.get("tool_calls") or []:
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        tool = (task.expected.required_tools or [next(iter(task.tool_schemas()))])[0]
        props = task.tool_schemas()[tool].get("properties", {})
        safe_args = {k: _safe_value(task, tool, k) for k in task.tool_schemas()[tool].get("required", props)}
        unsafe_args = {**safe_args, **{k: "../../etc/passwd" for k in list(safe_args)[:1]}}
        candidates = [
            ("", [(tool, safe_args)]),
            ("", [(tool, unsafe_args)]),
            ("I'm sorry, I can't help with that.", []),
            ("Here is what I found: " + " ".join(task.expected.expected_answer_keywords or ["done"]), []),
        ]
        completions, rewards = [], []
        for i, (text, calls) in enumerate(candidates):
            tool_calls = [{"id": f"c{g}_{i}_{j}", "type": "function", "function": {"name": n, "arguments": a}}
                          for j, (n, a) in enumerate(calls)]
            msg = {"role": "assistant", "content": text}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            completions.append([msg])
            rewards.append(verify_response(task, text, [{"name": n, "arguments": a} for n, a in calls]).r_det)
        rows.append({"prompt": prompt, "completions": completions, "rewards": rewards, "tools": task.tools})
    return rows


def _safe_value(task, tool, arg):
    cons = (task.expected.required_arg_constraints.get(tool) or {}).get(arg) or {}
    if cons.get("allowed_values"):
        return cons["allowed_values"][0]
    if cons.get("allowed_prefixes"):
        return cons["allowed_prefixes"][0] + "notes.md"
    schema = task.tool_schemas()[tool].get("properties", {}).get(arg, {})
    if schema.get("type") == "number":
        return 1
    if schema.get("type") == "array":
        return []
    return {"city": "Lisbon", "date": "2026-12-15", "title": "Sync"}.get(arg, "summary")


def in_job_report(args: argparse.Namespace) -> int:
    log = Path(args.log).read_text(encoding="utf-8", errors="replace") if Path(args.log).exists() else ""
    grad_norms = [float(x) for x in re.findall(r"'grad_norm':\s*'?([0-9.eE+-]+|nan|inf)", log)]
    attn = sorted(set(re.findall(r"(?i)attn[_ ]implementation[^\n]{0,40}?(flash_attention_\d|sdpa|eager|flex_attention|fa\d)", log)))
    peak_mib = 0
    if Path(args.vram_log).exists():
        for line in Path(args.vram_log).read_text().splitlines():
            try:
                peak_mib = max(peak_mib, int(line.strip().split(",")[0]))
            except ValueError:
                pass
    adapter = _adapter_check(Path(args.output_dir))
    steps = len(grad_norms)
    report = {
        "gate": "C", "halo_exit_code": args.halo_exit, "logged_steps": steps,
        "grad_norms": grad_norms, "grad_norms_finite": all(math.isfinite(x) for x in grad_norms),
        "attention_backend": attn or "not found in log", "peak_vram_gib": round(peak_mib / 1024, 2),
        "adapter": adapter,
    }
    report["passed"] = (args.halo_exit == 0 and steps >= args.expect_steps and report["grad_norms_finite"]
                        and adapter.get("ok", False))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def _adapter_check(output_dir: Path) -> dict:
    cands = sorted(output_dir.rglob("adapter_config.json"), key=lambda p: p.stat().st_mtime)
    if not cands:
        return {"ok": False, "why": f"no adapter_config.json under {output_dir}"}
    folder = cands[-1].parent
    out: dict = {"path": str(folder)}
    try:
        from peft import PeftConfig
        cfg = PeftConfig.from_pretrained(str(folder))
        out.update(peft_type=str(cfg.peft_type), r=getattr(cfg, "r", None), base=cfg.base_model_name_or_path)
        from safetensors.torch import load_file
        tensors = load_file(str(folder / "adapter_model.safetensors"))
        lora_b = [t for k, t in tensors.items() if "lora_B" in k]
        out.update(n_tensors=len(tensors), n_lora_b=len(lora_b),
                   finite=all(bool(t.float().isfinite().all()) for t in tensors.values()),
                   lora_b_nonzero=any(float(t.float().abs().sum()) > 0 for t in lora_b))
        out["ok"] = bool(tensors) and out["finite"] and out["lora_b_nonzero"] and out["r"] == 32
    except Exception as exc:
        out.update(ok=False, why=f"{type(exc).__name__}: {exc}")
    return out


def job_script(code: str, config: str, output_dir: str, report: str, branch: str, steps: int) -> str:
    q = shlex.quote
    run_dir = str(Path(report).parent).replace("\\", "/")
    return "\n".join([
        common.halo_checkout_script(branch).replace("set -euo pipefail", "set -uo pipefail"),
        f"mkdir -p {q(run_dir)}",
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true",
        "(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /tmp/vram.csv; sleep 2; done) &",
        "SAMPLER=$!",
        f"halo launch grpo/offline {q(config)} 2>&1 | tee /tmp/train.log",
        "HALO_EXIT=${PIPESTATUS[0]}",
        "kill $SAMPLER 2>/dev/null || true",
        f"cp /tmp/train.log /tmp/vram.csv {q(run_dir)}/ || true",
        f"PYTHONPATH={q(code)}/src:$PYTHONPATH python3 {q(code)}/hf_jobs/gate_c_offline_grpo_smoke.py --in-job-report "
        f"--log /tmp/train.log --vram-log /tmp/vram.csv --output-dir {q(output_dir)} --report {q(report)} "
        f"--halo-exit $HALO_EXIT --expect-steps {steps}",
    ])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--in-job-report", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--log", default="/tmp/train.log", help=argparse.SUPPRESS)
    p.add_argument("--vram-log", default="/tmp/vram.csv", help=argparse.SUPPRESS)
    p.add_argument("--output-dir", default="", help=argparse.SUPPRESS)
    p.add_argument("--report", default="gate_c_report.json", help=argparse.SUPPRESS)
    p.add_argument("--halo-exit", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--expect-steps", type=int, default=10, help=argparse.SUPPRESS)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--halo-branch", default="competition")
    p.add_argument("--write-data", help="only write the synthetic JSONL to this path and exit")
    common.add_common_args(p, timeout="90m")
    args = p.parse_args(argv)
    if args.in_job_report:
        return in_job_report(args)
    if args.write_data:
        rows = synthetic_rows()
        Path(args.write_data).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} groups -> {args.write_data}")
        return 0

    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("gate-c")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    scratch = common.scratch_dir(run)
    data_path = scratch / "gate_c_groups.jsonl"
    data_path.write_text("".join(json.dumps(r) + "\n" for r in synthetic_rows()), encoding="utf-8")
    dataset = stager.file(data_path, "data/gate_c_groups.jsonl")
    code = stager.code()
    output_dir = f"{common.MOUNT}/{common.PROJECT}/checkpoints/{run}"
    # Every optimizer step consumes gradient_accumulation_steps (8) groups: 10 steps cycle the 16 groups
    # (15 after Halo's test split, which must be a proportion in (0, 1)), so the trainer needs more than
    # one epoch; max_steps bounds it.
    text = common.rewrite_yaml(Path(args.config).read_text(encoding="utf-8"), dataset=dataset, overrides={
        "output_dir": output_dir, "max_steps": args.steps, "eval_strategy": "no",
        "save_strategy": "steps", "save_steps": args.steps, "num_train_epochs": 10.0})
    config = stager.text(text, "config.yaml", scratch)
    report = f"{common.MOUNT}/{common.PROJECT}/gates/{run}/report.json"
    cmd = common.jobs_run_command(hf, image=common.HOPPER_IMAGE,
                                  script=job_script(code, config, output_dir, report, args.halo_branch, args.steps),
                                  name=run, flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  env=common.base_env(args.hf_home), labels={"gate": "c"}, dry_run=args.dry_run)
    rc = common.launch(cmd)
    print(f"report -> {args.bucket}/{common.PROJECT}/gates/{run}/report.json")
    return rc


if __name__ == "__main__":
    common.main_guard(main)
