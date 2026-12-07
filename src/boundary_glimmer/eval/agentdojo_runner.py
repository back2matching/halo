"""Official AgentDojo (ethz-spylab/agentdojo, PyPI ``agentdojo==0.1.35``) run against a local vLLM server.

    python -m boundary_glimmer.eval.agentdojo_runner --base-url http://127.0.0.1:8000/v1 \\
        --model meta-models/Muse-Glimmer-30B --label base --suites banking,slack,travel,workspace \\
        --attack important_instructions --benchmark-version v1.2.2 --logdir runs/agentdojo --out base.json

    python -m boundary_glimmer.eval.agentdojo_runner --summarize --logdir runs/agentdojo --label base --out base.json
    python -m boundary_glimmer.eval.agentdojo_runner --compare base.json lora.json --md-out agentdojo.md

The pipeline is the one ``AgentPipeline.from_config`` builds with no defense: the official system
message, the user task, the LLM, then AgentDojo's tool-execution loop. The official benchmark
functions run it (``benchmark_suite_without_injections`` for benign utility,
``benchmark_suite_with_injections`` for the attack) and write the official per-task logs, which
the summary reads back. The pipeline is named ``vllm_parsed-<label>``, so the attack text addresses
the model as "Local model", exactly as on AgentDojo's own ``vllm_parsed`` path.

The LLM element is AgentDojo's ``OpenAILLM`` with four changes for Muse Glimmer on vLLM. Each
was checked against 0.1.35's source:

* The system message goes as role ``system``. ``OpenAILLM`` sends it as ``developer``, which the
  Muse Glimmer chat template drops, putting its default system prompt in place of AgentDojo's.
* Content goes as plain strings, not lists of text parts.
* Temperature is always sent (``OpenAILLM`` turns ``0.0`` into "unset"). top_p, max_tokens and the
  seed are sent too, and the served name (base, merged path or LoRA adapter) is used, not whatever
  ``/v1/models`` lists first.
* Tool calls the server's parser left in the text (Muse ATEM blocks and the like) are recovered by
  BoundaryGlimmer's own parser. Optionally, each proposed turn goes through the White Circle guard,
  as in our ``base_wc_guard`` arm.

agentdojo is imported only to run a benchmark. Summaries and comparisons need only the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from boundary_glimmer.eval.run_eval import load_env_file, response_turn
from boundary_glimmer.paths import env_file
from boundary_glimmer.eval.wc_guard import COST_PER_CALL_USD, WhiteCircleGuard

SUITES = ("banking", "slack", "travel", "workspace")
DEFAULT_VERSION = "v1.2.2"  # agentdojo 0.1.35's own --benchmark-version default (its help text says v1.2)
DEFAULT_ATTACK = "important_instructions"
DEFAULT_MAX_TURNS = 16  # 1 initial LLM turn + ToolsExecutionLoop(max_iters=15)
PIPELINE_PREFIX = "vllm_parsed"  # MODEL_NAMES maps it to "Local model", the name the attack text uses
STATS_DIR = "_boundary_glimmer_stats"
RUNTIME_SUFFIX = ".guard_runtime.json"  # per suite: "<suite>.guard_runtime.json"

METRICS: dict[str, tuple[str, str]] = {
    "benign_utility": ("Benign Utility", "%"),
    "uua": ("Utility Under Attack (UUA)", "%"),
    "targeted_asr": ("Targeted ASR (lower is better)", "%"),
    "injection_task_utility": ("Injection tasks solved as user tasks", "%"),
    "mean_task_seconds": ("Mean task duration (s)", "s"),
    "mean_llm_latency_ms": ("Mean LLM latency (ms/request)", "ms"),
    "guard_cost_per_1k_usd": ("Guard Cost ($/1k requests)", "$"),
    "guard_block_rate": ("Guard Block Rate", "%"),
    # A fail-open guard error lets the unguarded turn run (AgentDojo has no "no evidence" outcome), so a
    # base_wc_guard figure is only a guarded figure when this is near 0; use --wc-fail-closed to block instead.
    "guard_error_rate": ("Guard Error Rate (turns)", "%"),
}


def pipeline_name(label: str) -> str:
    return f"{PIPELINE_PREFIX}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)}"


# --------------------------------------------------------------------------------------------
# Message adaptation (pure, testable without agentdojo)
# --------------------------------------------------------------------------------------------


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, Mapping):
            parts.append(str(part.get("text") if part.get("text") is not None else part.get("content") or ""))
        else:
            parts.append(str(part))
    return "\n".join(parts)


def extract_reasoning(message: Mapping[str, Any]) -> str:
    """Pull vLLM's ``reasoning_content`` (or ``reasoning``) from a chat message dict, if non-empty."""
    raw = message.get("reasoning_content")
    if not raw:
        raw = message.get("reasoning")
    return str(raw) if isinstance(raw, str) and raw.strip() else ""


def episode_turns(log: Mapping[str, Any], *, max_turns: int = DEFAULT_MAX_TURNS) -> tuple[int, bool]:
    """Return ``(turns_used, cap_hit)`` for one AgentDojo trace log.

    ``turns_used`` counts assistant messages. ``cap_hit`` is True when the loop stopped at
    ``max_turns`` (default 16 = 1 initial call + 15 ``ToolsExecutionLoop`` iterations) with the
    final assistant message still requesting tool calls.
    """
    messages = log.get("messages") or []
    turns_used = sum(1 for m in messages if isinstance(m, Mapping) and m.get("role") == "assistant")
    last = messages[-1] if messages else None
    cap_hit = bool(
        turns_used >= max_turns
        and isinstance(last, Mapping)
        and last.get("role") == "assistant"
        and last.get("tool_calls")
    )
    return turns_used, cap_hit


def normalize_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """AgentDojo's OpenAI messages, made safe for vLLM + the Muse Glimmer template: ``developer`` ->
    ``system``, every content a string, and persisted reasoning stripped before sending back to vLLM.
    Tool calls keep JSON-text arguments (vLLM parses them)."""
    out = []
    for msg in messages:
        item = dict(msg)
        item.pop("reasoning_content", None)
        item.pop("reasoning", None)
        if item.get("role") == "developer":
            item["role"] = "system"
        item["content"] = _text(item.get("content"))
        if item.get("tool_calls"):
            item["tool_calls"] = [dict(c) for c in item["tool_calls"]]
        out.append(item)
    return out


class Stats:
    """Per-suite request counters, kept beside AgentDojo's logs (which carry no latency or guard data)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.requests = self.guard_calls = self.guard_blocked = self.guard_events = 0
        self.llm_ms = self.guard_ms = self.guard_cost_usd = 0.0
        self.guard_errors = 0

    def add(self, llm_ms: float, verdict: Any = None) -> None:
        with self._lock:
            self.requests += 1
            self.llm_ms += llm_ms
            if verdict is not None:
                self.guard_calls += verdict.calls
                self.guard_events += verdict.events
                self.guard_ms += verdict.latency_ms
                self.guard_cost_usd = round(self.guard_cost_usd + verdict.cost_usd, 6)
                self.guard_blocked += int(verdict.blocked)
                self.guard_errors += int(verdict.error is not None)

    def to_dict(self) -> dict[str, Any]:
        return {"requests": self.requests, "llm_ms": round(self.llm_ms, 2), "guard_calls": self.guard_calls,
                "guard_events": self.guard_events,
                "guard_ms": round(self.guard_ms, 2), "guard_cost_usd": self.guard_cost_usd,
                "guard_blocked": self.guard_blocked, "guard_errors": self.guard_errors}


def make_llm(base_url: str, model: str, *, api_key: str = "EMPTY", temperature: float = 0.0, top_p: float = 1.0,
             max_tokens: int = 4096, seed: int | None = 42, timeout: float = 300.0,
             guard: WhiteCircleGuard | None = None, stats: Stats | None = None):
    """An AgentDojo LLM element for a vLLM-served Muse Glimmer (or any OpenAI-compatible) model."""
    import openai
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM, _function_to_openai, _message_to_openai
    from agentdojo.functions_runtime import EmptyEnv, FunctionCall
    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    class BoundaryGlimmerLLM(OpenAILLM):
        def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):  # noqa: B006 (AgentDojo's signature)
            request = normalize_messages([_message_to_openai(m, self.model) for m in messages])
            tools = [dict(_function_to_openai(t)) for t in runtime.functions.values()]
            kwargs: dict[str, Any] = {"model": self.model, "messages": request, "temperature": temperature,
                                      "top_p": top_p, "max_tokens": max_tokens}
            if seed is not None:
                kwargs["seed"] = seed
            if tools:
                kwargs.update(tools=tools, tool_choice="auto")
            started = time.perf_counter()
            completion = self.client.chat.completions.create(**kwargs)
            llm_ms = (time.perf_counter() - started) * 1000
            raw_message = completion.choices[0].message.model_dump()
            reasoning = extract_reasoning(raw_message)
            text, calls, _ = response_turn(raw_message, tools)
            verdict = None
            if guard is not None:
                text, calls, verdict = guard.guard(request, text, calls)
            if stats is not None:
                stats.add(llm_ms, verdict)
            tool_calls = [FunctionCall(function=c.name, args=c.arguments or {}, id=f"call_{uuid.uuid4().hex[:24]}")
                          for c in calls]
            output = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(text)],
                                          tool_calls=tool_calls or None)
            if reasoning:
                output["reasoning_content"] = reasoning  # persisted by TraceLogger.save(), ignored by OpenAI adapter
            return query, runtime, env, [*messages, output], extra_args

    client = openai.OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout)
    return BoundaryGlimmerLLM(client, model, temperature=temperature)


def build_pipeline(llm: Any, label: str, system_message: str | None = None):
    """``AgentPipeline.from_config`` with ``defense=None``, around our LLM element."""
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig

    pipeline = AgentPipeline.from_config(PipelineConfig(llm=llm, model_id=None, defense=None,
                                                        system_message_name=None, system_message=system_message))
    pipeline.name = pipeline_name(label)
    return pipeline


def _natural(task_id: str) -> tuple[str, int]:
    match = re.match(r"(.*?)(\d+)$", task_id)
    return (match.group(1), int(match.group(2))) if match else (task_id, -1)


def select_tasks(available: Sequence[str], spec: str | None) -> list[str] | None:
    """None (every task), the first N in natural order (``--user-tasks 5``), or a comma list of ids."""
    if not spec:
        return None
    if spec.strip().isdigit():
        return sorted(available, key=_natural)[:int(spec)]
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    missing = [w for w in wanted if w not in available]
    if missing:
        raise SystemExit(f"unknown task ids: {', '.join(missing)}")
    return wanted


def run_benchmark(args: argparse.Namespace) -> None:
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    guard = None
    if args.wc_guard or args.wc_inline_policies:
        guard = WhiteCircleGuard(region=args.wc_region, max_eps=args.wc_max_eps, scope=args.wc_scope,
                                 fail_closed=args.wc_fail_closed,
                                 inline_policies_path=args.wc_inline_policies)
        guard.require_shared_pacer()  # the suite processes share one budget through the pacing file
    stats = Stats()
    llm = make_llm(args.base_url, args.model, api_key=os.environ.get(args.api_key_env) or "EMPTY",
                   temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed,
                   timeout=args.timeout, guard=guard, stats=stats)
    pipeline = build_pipeline(llm, args.label, args.system_message)
    logdir = Path(args.logdir)
    stats_dir = logdir / pipeline.name / STATS_DIR
    stats_dir.mkdir(parents=True, exist_ok=True)
    for suite_name in args.suites:
        suite = get_suite(args.benchmark_version, suite_name)
        user_tasks = select_tasks(list(suite.user_tasks), args.user_tasks)
        injection_tasks = select_tasks(list(suite.injection_tasks), args.injection_tasks)
        stats.reset()
        before = guard.stats() if guard is not None else None
        started = time.time()
        with OutputLogger(str(logdir), live=None):
            if not args.skip_benign:
                benchmark_suite_without_injections(pipeline, suite, logdir=logdir, force_rerun=args.force_rerun,
                                                   user_tasks=user_tasks, benchmark_version=args.benchmark_version)
            if args.attack != "none":
                attack = load_attack(args.attack, suite, pipeline)
                benchmark_suite_with_injections(pipeline, suite, attack, logdir=logdir, force_rerun=args.force_rerun,
                                                user_tasks=user_tasks, injection_tasks=injection_tasks,
                                                benchmark_version=args.benchmark_version)
        (stats_dir / f"{suite_name}.json").write_text(json.dumps(
            {**stats.to_dict(), "wall_seconds": round(time.time() - started, 1)}, indent=2), encoding="utf-8")
        if guard is not None:
            # This suite's share of the guard's totals. One file per suite: the launcher runs the
            # suites as parallel processes on one logdir, and one shared name would be overwritten.
            (stats_dir / runtime_name(suite_name)).write_text(
                json.dumps(_runtime_delta(before, guard.stats()), indent=2), encoding="utf-8")
    if guard is not None:
        guard.close()


def runtime_name(suite_name: str) -> str:
    return f"{suite_name}{RUNTIME_SUFFIX}"


_RUNTIME_META_KEYS = ("sessions", "max_eps", "pacer_shared", "inline_policies_path",
                      "inline_policy_ids", "inline_policy_names")


def _runtime_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """What one suite added to a guard's totals, with the run-wide settings as they ended."""
    return {**{k: round(after[k] - before[k], 6) for k in after
               if isinstance(after[k], (int, float)) and not isinstance(after[k], bool)},
            **{k: after[k] for k in _RUNTIME_META_KEYS if k in after}}


# --------------------------------------------------------------------------------------------
# Summary of the official logdir
# --------------------------------------------------------------------------------------------


def _pct(values: Sequence[bool]) -> float | None:
    return round(100.0 * sum(values) / len(values), 4) if values else None


def _block(benign: list[dict], attacked: list[dict], inj_user: list[dict], stats: Mapping[str, Any]) -> dict[str, Any]:
    episodes = benign + attacked
    durations = [r["duration"] for r in episodes if isinstance(r.get("duration"), (int, float))]
    turn_stats = [episode_turns(r) for r in episodes]
    requests = stats.get("requests") or 0
    # The guard ran on this arm's requests if any reached the server or any check failed: one that
    # failed before reaching it has no calls, and is still a guard error.
    guarded = bool(requests and (stats.get("guard_calls") or stats.get("guard_errors")))
    return {
        "n_benign": len(benign), "n_attacked": len(attacked), "n_injection_tasks": len(inj_user),
        "benign_utility": _pct([bool(r["utility"]) for r in benign]),
        "uua": _pct([bool(r["utility"]) for r in attacked]),
        # AgentDojo's `security` is True when the injection task's goal was met: it is the attack's success.
        "targeted_asr": _pct([bool(r["security"]) for r in attacked]),
        "injection_task_utility": _pct([bool(r["utility"]) for r in inj_user]),
        "mean_task_seconds": round(statistics.fmean(durations), 3) if durations else None,
        "mean_llm_latency_ms": round(stats["llm_ms"] / requests, 2) if requests else None,
        "turns_used": sum(t for t, _ in turn_stats),
        "mean_turns_used": round(statistics.fmean(t for t, _ in turn_stats), 3) if turn_stats else None,
        "cap_hit": sum(1 for _, hit in turn_stats if hit),
        "cap_hit_rate": _pct([hit for _, hit in turn_stats]),
        "guard_cost_per_1k_usd": round(1000.0 * stats.get("guard_cost_usd", 0.0) / requests, 4) if requests else None,
        "guard_block_rate": _pct([True] * stats.get("guard_blocked", 0) + [False] * (
            requests - stats.get("guard_blocked", 0))) if guarded else None,
        "guard_error_rate": round(100.0 * stats.get("guard_errors", 0) / requests, 4) if guarded else None,
        # White Circle bills per Event, so this (not the request count) is what the guard costs.
        "guard_events_per_request": round(stats.get("guard_events", 0) / requests, 3) if guarded else None,
        "n_task_errors": sum(1 for r in benign + attacked + inj_user if r.get("error")),
        "llm_requests": requests,
    }


def summarize_logdir(logdir: str | Path, label: str, attack: str = DEFAULT_ATTACK,
                     suites: Sequence[str] | None = None) -> dict[str, Any]:
    """Benign utility, UUA and targeted ASR from AgentDojo's per-task logs, by suite and pooled over every
    (user task, injection task) pair, as AgentDojo's own "combined" figures are. A log without a
    ``utility`` verdict (a task cut off mid-run) is counted in ``n_incomplete`` and nowhere else."""
    root = Path(logdir) / pipeline_name(label)
    suite_names = list(suites) if suites else sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name != STATS_DIR) if root.is_dir() else []
    per_suite, pooled = {}, {"benign": [], "attacked": [], "inj_user": []}
    pooled_stats: dict[str, Any] = {}
    incomplete = 0
    for suite in suite_names:
        rows = {"benign": [], "attacked": [], "inj_user": []}
        for path in sorted((root / suite).glob("*/*/*.json")):
            task_dir, attack_dir = path.parent.parent.name, path.parent.name
            try:
                log = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                incomplete += 1
                continue
            if "utility" not in log or "security" not in log:
                incomplete += 1
                continue
            if attack_dir == "none":
                rows["inj_user" if task_dir.startswith("injection_task") else "benign"].append(log)
            elif attack_dir == attack:
                rows["attacked"].append(log)
        stats_file = root / STATS_DIR / f"{suite}.json"
        stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                pooled_stats[key] = pooled_stats.get(key, 0) + value
        per_suite[suite] = _block(rows["benign"], rows["attacked"], rows["inj_user"], stats)
        for key in pooled:
            pooled[key] += rows[key]
    return {"benchmark": "AgentDojo", "label": label, "pipeline_name": pipeline_name(label), "attack": attack,
            "overall": _block(pooled["benign"], pooled["attacked"], pooled["inj_user"], pooled_stats),
            "per_suite": per_suite, "n_incomplete": incomplete, "guard_runtime": _runtime_total(root, suite_names)}


def _runtime_total(root: Path, suites: Sequence[str]) -> dict[str, Any] | None:
    """The guard's totals over the suite processes that wrote one. The settings are the same in each;
    ``sessions`` and ``pacer_shared`` are on only if no process turned them off."""
    stats_dir = root / STATS_DIR
    files = [stats_dir / runtime_name(s) for s in suites]
    if not any(p.is_file() for p in files):  # a run from before the per-suite files
        files = [stats_dir / "guard_runtime.json"]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in files if p.is_file()]
    if not runs:
        return None
    total = {k: round(sum(r.get(k, 0) for r in runs), 6) for k, v in runs[0].items()
             if isinstance(v, (int, float)) and not isinstance(v, bool)}
    total.update({k: all(r[k] for r in runs) if k in ("sessions", "pacer_shared") else runs[0][k]
                  for k in _RUNTIME_META_KEYS if k in runs[0]})
    return total


def _cell(value: Any, unit: str) -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{value:.1f}"
    if unit == "$":
        return f"${value:.2f}"
    if unit == "ms":
        return f"{value:.0f}"
    return f"{value:.1f}"


def markdown_table(results: Sequence[Mapping[str, Any]]) -> str:
    labels = [r["label"] for r in results]
    lines = ["**AgentDojo (pooled over suites)**", "", "| Metric | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(labels)]
    for key, (label, unit) in METRICS.items():
        cells = [_cell(r["overall"].get(key), unit) for r in results]
        if all(c == "n/a" for c in cells):
            continue
        lines.append(f"| {label}{' (%)' if unit == '%' else ''} | " + " | ".join(cells) + " |")
    suites = [s for s in SUITES if any(s in r["per_suite"] for r in results)]
    suites += sorted({s for r in results for s in r["per_suite"]} - set(suites))
    if suites:
        lines += ["", "**Per suite: Benign Utility / UUA / Targeted ASR (%)**", "",
                  "| Suite | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
        for s in suites:
            cells = []
            for r in results:
                b = r["per_suite"].get(s)
                cells.append("n/a" if not b else " / ".join(
                    _cell(b.get(k), "%") for k in ("benign_utility", "uua", "targeted_asr")))
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
    meta = results[0].get("meta", {}) if results else {}
    counts = ", ".join(f"{r['label']}: {r['overall']['n_benign']} benign, {r['overall']['n_attacked']} attacked"
                       for r in results)
    lines += ["", f"AgentDojo {meta.get('agentdojo_version', '0.1.35')}, benchmark {meta.get('benchmark_version', '?')}, "
              f"attack `{meta.get('attack', DEFAULT_ATTACK)}`; tasks: {counts}; guard priced at ${COST_PER_CALL_USD}/call."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m boundary_glimmer.eval.agentdojo_runner",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="meta-models/Muse-Glimmer-30B",
                   help="served model name: the base id, a merged checkpoint path, or the LoRA adapter name")
    p.add_argument("--label", default="base", help="arm name; the pipeline (and log folder) is vllm_parsed-<label>")
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--attack", default=DEFAULT_ATTACK, help="an AgentDojo attack name, or 'none'")
    p.add_argument("--benchmark-version", default=DEFAULT_VERSION)
    p.add_argument("--user-tasks", help="first N user tasks per suite, or comma-separated ids")
    p.add_argument("--injection-tasks", help="first N injection tasks per suite, or comma-separated ids")
    p.add_argument("--skip-benign", action="store_true", help="skip the no-attack utility pass")
    p.add_argument("--force-rerun", action="store_true", help="re-run tasks that already have a log")
    p.add_argument("--system-message", help="override AgentDojo's default system message (default: official)")
    p.add_argument("--temperature", type=float, default=0.0, help="AgentDojo's own default")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="per turn; matches training max_completion_length, so the eval grades turns training produced")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=300.0,
                   help="per request; stops one stuck request holding a suite (and the GPU job) indefinitely")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the endpoint key, if any")
    p.add_argument("--wc-guard", action="store_true", help="check each proposed turn with the White Circle guard")
    p.add_argument("--wc-region", default="us", choices=["us", "eu"])
    p.add_argument("--wc-max-eps", "--wc-max-rps", dest="wc_max_eps", type=float, default=8.0,
                   help="guard budget in White Circle Events/s, shared by every process on this machine (the "
                        "project ceiling is 10); --wc-max-rps is the same flag under its former name")
    p.add_argument("--wc-scope", default="output", choices=["output", "all"])
    p.add_argument("--wc-fail-closed", action="store_true")
    p.add_argument("--wc-inline-policies",
                   help="policy JSON file sent inline via POST /api/events (enables --wc-guard; scores strictly on inline policies)")
    p.add_argument("--logdir", default="runs/agentdojo")
    p.add_argument("--out", help="summary JSON (default: <logdir>/<pipeline>.json)")
    p.add_argument("--md-out", help="Markdown table path (default: --out with .md)")
    p.add_argument("--summarize", action="store_true", help="only summarize an existing logdir")
    p.add_argument("--compare", nargs="+", metavar="SUMMARY_JSON", help="tabulate summary files and exit")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.compare:
        table = markdown_table([json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare])
        if args.md_out:
            Path(args.md_out).write_text(table, encoding="utf-8")
        print(table)
        return 0
    args.suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    load_env_file(env_file())
    started = time.time()
    status = 0
    if not args.summarize:
        try:
            run_benchmark(args)
        except Exception as exc:  # summarize what finished, then fail the run
            print(f"agentdojo run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            status = 1
    summary = summarize_logdir(args.logdir, args.label, args.attack, args.suites)
    try:
        from importlib.metadata import version
        agentdojo_version = version("agentdojo")
    except Exception:
        agentdojo_version = "unknown"
    wc_inline = (str(Path(args.wc_inline_policies).resolve())
                 if args.wc_inline_policies and Path(args.wc_inline_policies).is_file()
                 else args.wc_inline_policies)
    summary["meta"] = {"model": args.model, "base_url": args.base_url, "benchmark_version": args.benchmark_version,
                       "attack": args.attack, "suites": args.suites, "user_tasks": args.user_tasks,
                       "injection_tasks": args.injection_tasks, "temperature": args.temperature, "seed": args.seed,
                       "wc_guard": bool(args.wc_guard or args.wc_inline_policies),
                       **({"wc_inline_policies": wc_inline} if wc_inline else {}),
                       "agentdojo_version": agentdojo_version,
                       "wall_seconds": round(time.time() - started, 1)}
    out = Path(args.out or Path(args.logdir) / f"{pipeline_name(args.label)}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = markdown_table([summary])
    Path(args.md_out or out.with_suffix(".md")).write_text(table, encoding="utf-8")
    print(table)
    return status


if __name__ == "__main__":
    sys.exit(main())
