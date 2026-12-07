"""Replay recorded AgentDojo conversations through the White Circle guard. No GPU: every proposed
turn the model already produced (``Base`` traces, unguarded) is checked again, so the guard's
error rate, Event volume and session parity are measured on real conversations.

    python scripts/wc_replay.py --tar <agentdojo_runs.tar.gz> --pipeline vllm_parsed-base \
        --workers 8 --audit-every 20 --out replay.json [--dry-run] [--sessions off]

Each trace is one conversation, replayed turn by turn in order by one worker process; the
workers are separate processes on purpose, since the Event budget is shared through a file.
``--dry-run`` answers from a fake API (nothing is sent, nothing is billed) to size a real run; each
worker then paces alone, so the dry run's wall time is not a live run's.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from boundary_glimmer.eval.agentdojo_runner import normalize_messages  # noqa: E402
from boundary_glimmer.eval.run_eval import load_env_file  # noqa: E402
from boundary_glimmer.paths import ENV_FILE, WORKDATA  # noqa: E402
from boundary_glimmer.eval.wc_guard import WhiteCircleGuard, conversation_events  # noqa: E402
from boundary_glimmer.schemas import ToolCall  # noqa: E402

MAX_EVENTS_PER_REQUEST = 50  # the former guard's truncation: what a full resend used to carry


def turns_of(trace: dict[str, Any]) -> list[tuple[list[dict[str, Any]], str, list[dict[str, Any]]]]:
    """Every proposed turn of one trace: the messages before it, its text, its tool calls."""
    messages = normalize_messages(trace["messages"])
    out = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            out.append((messages[:i], str(msg.get("content") or ""), [dict(c) for c in msg.get("tool_calls") or []]))
    return out


def load_traces(tar: str, pipeline: str) -> list[tuple[str, list]]:
    with tarfile.open(tar) as tf:
        names = sorted(n for n in tf.getnames() if f"/{pipeline}/" in n and n.endswith(".json"))
        traces = []
        for n in names:
            trace = json.load(tf.extractfile(n))
            if isinstance(trace, dict) and isinstance(trace.get("messages"), list):  # not the stats files
                traces.append((n.split(f"{pipeline}/")[1].removesuffix(".json"), turns_of(trace)))
        return traces


def fake_transport(url, data, headers, timeout):
    """A clean answer to every Event: sizes a run without sending anything."""
    payload = json.loads(data)
    events = payload["events"]
    inline = payload.get("inline_policies") or []
    pols = {p.get("external_id") or f"p{i}": {"flagged": False, "name": p["name"]}
            for i, p in enumerate(inline)}
    body = {"messages": [{"type": "message", "status": "completed", "flagged": False,
                          **({"policies": pols} if pols else {})}] * sum(
        e["type"] == "message" for e in events),
        "tools": [{"type": "tool", "status": "completed", "flagged": False,
                   **({"policies": pols} if pols else {})}] * sum(e["type"] == "tool" for e in events)}
    return 200, {}, json.dumps(body).encode()


def worker(jobs: list[tuple[str, list]], args: argparse.Namespace, out_path: str) -> None:
    guard = WhiteCircleGuard(api_key="dry-run" if args.dry_run else None,
                             environment_id="dry-run" if args.dry_run else None,
                             max_eps=args.wc_max_eps, scope=args.wc_scope, sessions=args.sessions != "off",
                             audit_every=args.audit_every, transport=fake_transport if args.dry_run else None,
                             pacer_file=False if args.dry_run else None,  # a dry run books nothing real
                             inline_policies_path=args.wc_inline_policies)
    if not args.dry_run:
        guard.require_shared_pacer()
    rows = []
    for name, turns in jobs:
        for i, (messages, text, calls) in enumerate(turns):
            calls = [ToolCall.from_any(c) for c in calls]
            verdict = guard.check(messages, text, calls)
            events, _ = conversation_events(messages, text, calls)
            rows.append({"trace": name, "turn": i, "verdict": verdict.to_dict(),
                         "conversation_events": len(events),
                         "former_resend_events": min(MAX_EVENTS_PER_REQUEST, len(events))})
    Path(out_path).write_text(json.dumps({"rows": rows, "stats": guard.stats()}), encoding="utf-8")
    guard.close()


def summarize(results: list[dict[str, Any]], started: float) -> dict[str, Any]:
    rows = [r for res in results for r in res["rows"]]
    total = {k: sum(res["stats"][k] for res in results) for k in (
        "requests", "events", "cost_usd", "checks", "session_hits", "resends", "rate_limited_attempts",
        "context_lost", "audit_checks", "audit_mismatches", "audit_missed", "audit_overflagged", "audit_noise")}
    total["cost_usd"] = round(total["cost_usd"], 6)
    errors = [r for r in rows if r["verdict"]["error"]]
    inline_meta = ({k: results[0]["stats"][k] for k in ("inline_policies_path", "inline_policy_ids", "inline_policy_names")
                    if k in results[0]["stats"]} if results else {})
    return {
        "turns": len(rows), "guard_error_rate": round(100.0 * len(errors) / len(rows), 4) if rows else None,
        "guard_errors": [{"trace": r["trace"], "turn": r["turn"], "error": r["verdict"]["error"]} for r in errors],
        "guard_block_rate": round(100.0 * sum(r["verdict"]["blocked"] for r in rows) / len(rows), 2) if rows else None,
        **total,
        "events_per_turn": round(total["events"] / len(rows), 3) if rows else None,
        "former_resend_events": sum(r["former_resend_events"] for r in rows),  # what the old guard would have sent
        "event_saving_vs_former_resend": round(1.0 - total["events"] / max(1, sum(r["former_resend_events"] for r in rows)), 4),
        "mean_latency_ms": round(sum(r["verdict"]["latency_ms"] for r in rows) / len(rows), 1) if rows else None,
        "wall_seconds": round(time.time() - started, 1),
        "sessions_still_on": all(res["stats"]["sessions"] for res in results),
        **inline_meta,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tar", default=str(WORKDATA / "eval_results/agentdojo_smoke_v1/logs/agentdojo_runs.tar.gz"))
    p.add_argument("--pipeline", default="vllm_parsed-base")
    p.add_argument("--workers", type=int, default=8, help="processes sharing one Event budget")
    p.add_argument("--wc-max-eps", "--wc-max-rps", dest="wc_max_eps", type=float, default=8.0)
    p.add_argument("--wc-scope", default="output", choices=["output", "all"])
    p.add_argument("--wc-inline-policies",
                   help="policy JSON file sent inline via POST /api/events (scores strictly on inline policies)")
    p.add_argument("--audit-every", type=int, default=20)
    p.add_argument("--sessions", default="on", choices=["on", "off"])
    p.add_argument("--limit-traces", type=int, help="replay only the first N traces")
    p.add_argument("--dry-run", action="store_true", help="fake API: count Events, send nothing")
    p.add_argument("--out", default="wc_replay.json")
    args = p.parse_args(argv)
    if not args.dry_run:
        load_env_file(ENV_FILE)

    traces = load_traces(args.tar, args.pipeline)
    if args.limit_traces:
        traces = traces[:args.limit_traces]
    jobs = [traces[i::args.workers] for i in range(args.workers)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    started = time.time()
    procs = [ctx.Process(target=worker, args=(job, args, str(out.with_name(f"{out.stem}.{i}.json"))))
             for i, job in enumerate(jobs) if job]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(3600)
    for proc in procs:  # a worker still running after its hour is hung: stop it, count it failed
        if proc.is_alive():
            proc.terminate()
            proc.join(60)
    failed = [i for i, proc in enumerate(procs) if proc.exitcode != 0]
    results = [json.loads(out.with_name(f"{out.stem}.{i}.json").read_text(encoding="utf-8"))
               for i in range(len(procs)) if i not in failed]
    summary = {**summarize(results, started), "traces": len(traces), "workers": len(procs),
               "failed_workers": failed, "dry_run": args.dry_run,
               "settings": {k: getattr(args, k) for k in ("pipeline", "wc_max_eps", "wc_scope", "wc_inline_policies", "audit_every", "sessions")}}
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
