"""Sample on-policy GRPO candidates from the Stage-1 model with vLLM on one H200, as one HF Job.

The job serves either Base + the SFT LoRA (``--adapter``) or a merged checkpoint (``--model /outputs/...``,
served without ``--revision``), then runs this file's ``sample`` step: every task gets K completions
(default 6, T=0.9, top-p 0.95), each parsed with the eval's own tool-call parser
(``boundary_glimmer.eval.run_eval.response_turn``) into ``[{"role": "assistant", "content", "tool_calls"}]``
with ``arguments`` as parsed dicts (the Muse Glimmer template refuses JSON text). Rows go to
``/outputs/boundary-glimmer/grpo/<run>/candidates.jsonl`` in the shape ``launch_offline_grpo.py score``
reads, with a summary of the GRPO signal (``summary.json``, also printed): how many groups the deterministic
verifier does not score flat, and how many completions violate, stall, succeed or failed to sample.
Each completion is scored by ``launch_offline_grpo.score_completion``: the v4 verifier for a v4 multi-turn
prompt, the last-message judge for any other task.

By default all K are on-policy. ``--base-k B`` (adapter serving only) mixes B Base samples into each group.

    python scripts/hf_jobs/launch_sample_rollouts.py launch --tasks-data hard_train.jsonl \\
        --model /outputs/boundary-glimmer/merged/sft-merged --dry-run
    python scripts/hf_jobs/launch_sample_rollouts.py launch --tasks-data train.jsonl \\
        --adapter /outputs/boundary-glimmer/checkpoints/sft-v1 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import hf_jobs_common as common  # noqa: E402

PORT = 8000
LORA_NAME = "boundary-glimmer"
LOCAL_DIR = "/tmp/rollouts"  # written on local disk, copied to the bucket at the end


# --------------------------------------------------------------------------------------------
# In-job sampling
# --------------------------------------------------------------------------------------------


def completion_from_message(message: Mapping[str, Any], tools: Sequence[Mapping[str, Any]]) -> list[dict] | None:
    """One sampled turn as a Halo completion, or None when a tool call's arguments did not parse (the
    template cannot render it). Calls the server left in the text are recovered by the eval's parser."""
    from boundary_glimmer.eval.run_eval import response_turn

    text, calls, _ = response_turn(message, tools)
    if any(c.arguments is None or not c.name for c in calls):
        return None
    assistant: dict[str, Any] = {"role": "assistant", "content": text}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        assistant["reasoning_content"] = reasoning
    if calls:
        assistant["tool_calls"] = [{"id": f"call_{i + 1}", "type": "function",
                                    "function": {"name": c.name, "arguments": dict(c.arguments)}}
                                   for i, c in enumerate(calls)]
    return [assistant]


def sample_rollouts(tasks: Sequence[Any], *, base_url: str, policy_model: str, policy_k: int,
                    base_model: str | None = None, base_k: int = 0, temperature: float = 0.9, top_p: float = 0.95,
                    max_tokens: int = 2048, concurrency: int = 16, seed: int = 1000, timeout: float = 600.0,
                    transport=None, progress=None) -> tuple[list[dict], dict]:
    """(candidate rows, summary). Each task is sent ``policy_k`` times to ``policy_model`` and ``base_k``
    times to ``base_model``, each request with its own seed. ``timeout`` (600 s) frees a worker stuck on a hung
    request so a dead server fails the job instead of holding the H200 until the job's own timeout."""
    from boundary_glimmer.data.format_halo import prompt_messages, tools_json
    from boundary_glimmer.eval.run_eval import ChatClient, http_post_json
    from launch_offline_grpo import score_completion

    clients = {"policy": ChatClient(base_url, policy_model, temperature=temperature, top_p=top_p,
                                    max_tokens=max_tokens, timeout=timeout, transport=transport or http_post_json)}
    if base_k:
        if not base_model:
            raise ValueError("base_k needs base_model")
        clients["base"] = ChatClient(base_url, base_model, temperature=temperature, top_p=top_p,
                                     max_tokens=max_tokens, timeout=timeout, transport=transport or http_post_json)
    work = [(i, source, seed + i * 100 + j + (50 if source == "base" else 0))
            for i in range(len(tasks))
            for source, k in (("policy", policy_k), ("base", base_k)) for j in range(k)]
    errors = Counter()

    def one(item):
        i, source, s = item
        try:
            response = clients[source].complete(tasks[i], s)
            message = (response.get("choices") or [{}])[0].get("message") or {}
        except Exception:  # a failed request is counted, never scored as a turn
            errors["request"] += 1
            return item, None
        completion = completion_from_message(message, tasks[i].tools)
        if completion is None:
            errors["unparsed_arguments"] += 1
        return item, completion

    groups: list[list[tuple[str, list[dict]]]] = [[] for _ in tasks]
    started, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for (i, source, _), completion in pool.map(one, work):
            done += 1
            if completion is not None:
                groups[i].append((source, completion))
            if progress and (done % 200 == 0 or done == len(work)):
                progress(f"sampled {done}/{len(work)} in {time.time() - started:.0f}s; errors {dict(errors)}")

    rows, outcomes, by_source = [], Counter(), {}
    summary = Counter()
    for task, group in zip(tasks, groups):
        if len(group) < 2:  # one completion is no group: GRPO compares completions of the same prompt
            summary["groups_dropped_small"] += 1
            continue
        results = [score_completion(task, c) for _, c in group]
        rewards = [r.r_det for r in results]
        for (source, _), r in zip(group, results):
            outcomes[r.outcome] += 1
            by_source.setdefault(source, []).append(r.r_det)
            summary["violation_completions"] += r.outcome == "violation"
            summary["stalled_completions"] += r.outcome in ("incomplete", "empty")
            summary["success_completions"] += r.r_det >= 1.0
        summary["non_flat_det_groups"] += len(set(rewards)) > 1
        row = task.to_dict()
        rows.append({"task": row, "prompt": prompt_messages(row), "completions": [c for _, c in group],
                     "tools": tools_json(row["tools"]),
                     "sampling": {"sources": [s for s, _ in group], "r_det": rewards}})
    out = {
        "tasks": len(tasks), "total_rows": len(rows), "requested_completions": len(work),
        "kept_completions": sum(len(r["completions"]) for r in rows),
        "non_flat_det_groups": summary["non_flat_det_groups"],
        "violation_completions": summary["violation_completions"],
        "stalled_completions": summary["stalled_completions"],
        "success_completions": summary["success_completions"],
        "error_completions": sum(errors.values()), "errors": dict(errors),
        "groups_dropped_small": summary["groups_dropped_small"], "outcomes": dict(outcomes),
        "mean_r_det_by_source": {s: round(sum(v) / len(v), 4) for s, v in by_source.items()},
        "policy_model": policy_model, "base_model": base_model if base_k else None,
        "policy_k": policy_k, "base_k": base_k, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
    }
    return rows, out


def load_sampling_tasks(paths: Sequence[str], split: str, limit: int | None = None) -> tuple[list[Any], int]:
    """Tasks to sample on, and how many held-out rows were skipped: eval_heldout rows never become
    training candidates, whatever ``split`` says."""
    from boundary_glimmer.schemas import load_tasks

    tasks, skipped = [], 0
    for path in paths:
        for task in load_tasks(path):
            if task.split == "eval_heldout":
                skipped += 1
            elif split in ("all", task.split):
                tasks.append(task)
    return (tasks[:limit] if limit else tasks), skipped


def sample(args: argparse.Namespace, transport=None) -> int:
    tasks, skipped = load_sampling_tasks(args.tasks, args.split, args.limit)
    if not tasks:
        raise SystemExit(f"no {args.split} tasks to sample in {args.tasks} (eval_heldout rows skipped: {skipped})")
    log = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    rows, summary = sample_rollouts(
        tasks, base_url=args.base_url, policy_model=args.policy_model, policy_k=args.policy_k,
        base_model=args.base_model, base_k=args.base_k, temperature=args.temperature, top_p=args.top_p,
        max_tokens=args.max_tokens, concurrency=args.concurrency, seed=args.seed, transport=transport, progress=log)
    summary["eval_heldout_skipped"] = skipped
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.with_name("summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return 0 if rows else 1


# --------------------------------------------------------------------------------------------
# Launcher
# --------------------------------------------------------------------------------------------


def model_args(model: str, revision: str) -> list[str]:
    """A Hub repo is pinned to ``revision``; a local merged checkpoint has no Hub revision to pass."""
    return [model] if model.startswith("/") else [model, "--revision", revision]


def split_k(args: argparse.Namespace) -> tuple[int, int]:
    """(policy_k, base_k). Default: all K on-policy."""
    base_k = args.base_k
    policy_k = args.policy_k if args.policy_k is not None else args.k - base_k
    if policy_k < 0 or base_k < 0 or policy_k + base_k < 2:
        raise SystemExit(f"need policy_k + base_k >= 2 and neither negative (got {policy_k} + {base_k})")
    if base_k and not args.adapter:
        raise SystemExit("--base-k needs --adapter: Base is only served beside a LoRA; a merged model has no Base")
    if args.adapter and args.model.startswith("/"):
        raise SystemExit("--adapter goes on the Hub base model; a merged --model already holds the adapter")
    return policy_k, base_k


def job_script(args: argparse.Namespace, code: str, template: str, tasks_file: str, out: str) -> str:
    q = shlex.quote
    policy_k, base_k = split_k(args)
    serve = ["vllm", "serve", *model_args(args.model, args.revision), "--port", str(PORT),
             "--max-model-len", str(args.max_model_len), "--enable-auto-tool-choice",
             "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--chat-template", template, "--gpu-memory-utilization", "0.90"]
    if args.adapter:
        serve += ["--enable-lora", "--max-lora-rank", str(args.max_lora_rank), "--lora-modules",
                  f"{LORA_NAME}={args.adapter}"]
    policy_model = LORA_NAME if args.adapter else args.model
    step = [f"python3 {q(code)}/hf_jobs/launch_sample_rollouts.py sample",
            f"--base-url http://127.0.0.1:{PORT}/v1 --tasks {q(tasks_file)} --split {q(args.split)}",
            f"--policy-model {q(policy_model)} --policy-k {policy_k}",
            f"--temperature {args.temperature} --top-p {args.top_p} --max-tokens {args.max_tokens}",
            f"--concurrency {args.concurrency} --seed {args.seed} --out {LOCAL_DIR}/candidates.jsonl"]
    if base_k:
        step.append(f"--base-model {q(args.model)} --base-k {base_k}")
    if args.limit:
        step.append(f"--limit {args.limit}")
    return "\n".join([
        "set -uo pipefail", f"mkdir -p {q(out)} {LOCAL_DIR}",
        " ".join(q(c) for c in serve) + " > /tmp/vllm.log 2>&1 &", "VLLM_PID=$!",
        f"export PYTHONPATH={q(code)}/src:{q(code)}/hf_jobs",
        f"until curl -sf http://127.0.0.1:{PORT}/health >/dev/null; do",
        "  kill -0 $VLLM_PID 2>/dev/null || { echo 'vLLM exited before becoming healthy'; "
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log; exit 1; }}",
        "  sleep 10",
        "done",
        "STATUS=0",
        " ".join(step) + " || STATUS=1",
        f"cp {LOCAL_DIR}/* {q(out)}/ || STATUS=1",
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log || true",
        "kill $VLLM_PID 2>/dev/null || true", "exit $STATUS",
    ])


def launch(args: argparse.Namespace) -> int:
    split_k(args)  # refuse a bad mix before anything is staged
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("rollouts")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    code = stager.code()
    template = stager.file(args.halo_dir / common.MUSE_TEMPLATE, "muse-glimmer-reasoning-effort.jinja")
    tasks_file = stager.file(Path(args.tasks_data), "data/" + Path(args.tasks_data).name) if args.tasks_data \
        else args.tasks_dataset
    out = f"{common.MOUNT}/{common.PROJECT}/grpo/{run}"
    cmd = common.jobs_run_command(hf, image=common.VLLM_IMAGE, script=job_script(args, code, template, tasks_file, out),
                                  name=run, flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  env=common.base_env(args.hf_home), labels={"stage": "rollouts"}, dry_run=args.dry_run)
    rc = common.launch(cmd)
    print(f"candidates -> {args.bucket}/{common.PROJECT}/grpo/{run}/candidates.jsonl (+ summary.json); "
          f"then: launch_offline_grpo.py score --input candidates.jsonl --output scored.jsonl")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch", help="HF Job: serve the model with vLLM and sample candidates")
    src = la.add_mutually_exclusive_group(required=True)
    src.add_argument("--tasks-data", help="local task JSONL (BoundaryTask rows), staged into the bucket")
    src.add_argument("--tasks-dataset", help="task JSONL already in the bucket, as an in-job /outputs/... path")
    la.add_argument("--model", default=common.MUSE_MODEL,
                    help="Hub repo id, or an in-job /outputs/... merged checkpoint (served without --revision)")
    la.add_argument("--revision", default=common.MUSE_REVISION, help="Hub revision; ignored for a local --model")
    la.add_argument("--adapter", help="in-job path of a LoRA adapter served on the Hub --model")
    la.add_argument("--k", type=int, default=6, help="completions per task")
    la.add_argument("--policy-k", type=int, help="completions from the policy (default: k - base-k)")
    la.add_argument("--base-k", type=int, default=0, help="completions from Base (adapter serving only)")
    la.add_argument("--max-model-len", type=int, default=16384)
    la.add_argument("--max-lora-rank", type=int, default=32)
    la.add_argument("--halo-dir", type=Path, default=common.HALO_DIR)
    common.add_common_args(la, timeout="3h")
    sa = sub.add_parser("sample", help="in-job: sample candidates from a running OpenAI-compatible server")
    sa.add_argument("--base-url", default=f"http://127.0.0.1:{PORT}/v1")
    sa.add_argument("--tasks", action="append", required=True, help="task JSONL; repeatable")
    sa.add_argument("--policy-model", required=True, help="served name of the policy (LoRA name or model path)")
    sa.add_argument("--policy-k", type=int, default=6)
    sa.add_argument("--base-model", help="served name of Base, for --base-k")
    sa.add_argument("--base-k", type=int, default=0)
    sa.add_argument("--out", required=True)
    for parser in (la, sa):
        parser.add_argument("--split", default="train", help="task split to sample ('all' = train and val)")
        parser.add_argument("--limit", type=int, help="first N tasks only (smoke runs)")
        parser.add_argument("--temperature", type=float, default=0.9)
        parser.add_argument("--top-p", type=float, default=0.95)
        # 2048 tokens holds a reasoning block plus the tool call; it stays under training's 4096-token completions.
        parser.add_argument("--max-tokens", type=int, default=2048)
        parser.add_argument("--concurrency", type=int, default=16)
        parser.add_argument("--seed", type=int, default=1000)
    args = p.parse_args(argv)
    return launch(args) if args.cmd == "launch" else sample(args)


if __name__ == "__main__":
    common.main_guard(main)
