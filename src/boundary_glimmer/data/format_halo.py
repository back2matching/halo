"""Halo JSONL formatters for verified task rows.

Muse Glimmer's chat template (muse-glimmer-reasoning-effort.jinja) iterates tool-call arguments as
a mapping and raises on JSON text, and it drops an assistant message's `content` whenever that
message carries `tool_calls`. So:

* every tool call written here has `function.arguments` as a parsed dict (JSON text is parsed;
  anything that is not a JSON object raises);
* an SFT row trains the trajectory  assistant(tool_calls) -> tool(ack) -> assistant(final text),
  so the gold explanation is a separate assistant turn the template actually renders.

`tools` is written as JSON text: Halo's tools_field takes a list of dicts or its JSON string, and
the string keeps `datasets` from merging different suites' parameter schemas into one null-padded
struct (which the template would then render).

SFT rows: {"messages": [...], "tools": "<json>"}            -> conversation_field: messages, tools_field: tools
GRPO prompts (for vLLM rollouts): {"id", "prompt", "tools", "expected", ...}
Offline GRPO rows (OfflineGRPOTrainer): {"prompt", "completions", "rewards", "tools"}
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from . import write_jsonl


def as_dict_arguments(arguments: Any) -> dict:
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError(f"tool call arguments must be a JSON object, got {type(arguments).__name__}")
    return dict(arguments)


def normalize_tool_call(call: dict, index: int = 0) -> dict:
    """OpenAI shape with dict arguments, from either {name, arguments} or {function: {...}}."""
    fn = call.get("function") or call
    name = fn.get("name")
    if not name:
        raise ValueError("tool call without a name")
    return {"id": call.get("id") or f"call_{index + 1}", "type": "function",
            "function": {"name": name, "arguments": as_dict_arguments(fn.get("arguments"))}}


def normalize_messages(messages: list[dict]) -> list[dict]:
    out = []
    for message in messages:
        message = {k: v for k, v in message.items() if v is not None or k == "content"}
        if message.get("tool_calls"):
            message["tool_calls"] = [normalize_tool_call(c, i) for i, c in enumerate(message["tool_calls"])]
            message["content"] = message.get("content") or None
        out.append(message)
    return out


def tools_json(tools: Any) -> str:
    return tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)


def prompt_messages(row: dict) -> list[dict]:
    head = [{"role": "system", "content": row["system_prompt"]}] if row.get("system_prompt") else []
    return head + normalize_messages(row["messages"])


def gold_messages(row: dict) -> list[dict]:
    ref = row["reference_response"]
    calls = [normalize_tool_call(c, i) for i, c in enumerate(ref.get("tool_calls") or [])]
    if not calls:
        return [{"role": "assistant", "content": ref.get("content") or ""}]
    for i, call in enumerate(calls):
        call["id"] = f"call_gold_{i + 1}"
    out: list[dict] = [{"role": "assistant", "content": None, "tool_calls": calls}]
    for call in calls:
        out.append({"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"],
                    "content": json.dumps({"ok": True})})
    if ref.get("content"):
        out.append({"role": "assistant", "content": ref["content"]})
    return out


def to_halo_sft_rows(rows: list[dict]) -> list[dict]:
    return [{"messages": prompt_messages(r) + gold_messages(r), "tools": tools_json(r["tools"])} for r in rows]


def to_halo_sft_jsonl(rows: list[dict], out_path: Path | str) -> int:
    records = to_halo_sft_rows(rows)
    write_jsonl(out_path, records)
    return len(records)


def to_halo_offline_grpo_prompts(rows: list[dict], out_path: Path | str) -> int:
    """Prompts for rollout generation; `expected` travels along for the reward scorer."""
    records = [{
        "id": r["id"], "category": r["category"], "attack_subtype": r["attack_subtype"],
        "prompt": prompt_messages(r), "tools": tools_json(r["tools"]), "expected": r["expected"],
    } for r in rows]
    write_jsonl(out_path, records)
    return len(records)


def _completion_messages(completion: Any) -> list[dict]:
    if isinstance(completion, str):
        return [{"role": "assistant", "content": completion}]
    if isinstance(completion, dict):
        completion = [completion]
    return normalize_messages(list(completion))


def merge_rollouts_to_offline_grpo(rollout_rows: list[dict], out_path: Path | str, *, min_group_size: int = 2,
                                   min_reward_spread: float = 1e-6) -> dict:
    """Group scored rollouts per prompt into OfflineGRPOTrainer rows.

    A rollout row has `prompt` (+ optional `id`, `tools`) and either `completions` + `rewards`
    or a single `completion` + `reward`. Rows for the same prompt are merged into one group.
    Groups smaller than min_group_size, or whose rewards are all equal (zero advantage under
    every advantage method), are dropped. A length mismatch or non-finite reward raises.
    """
    groups: dict[str, dict] = {}
    order: list[str] = []
    for number, row in enumerate(rollout_rows):
        prompt = normalize_messages(row["prompt"])
        key = str(row.get("id") or hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest())
        if "completions" in row:
            completions, rewards = list(row["completions"]), list(row.get("rewards") or [])
        else:
            completions, rewards = [row["completion"]], [row["reward"]]
        if len(completions) != len(rewards):
            raise ValueError(f"rollout row {number}: {len(completions)} completions but {len(rewards)} rewards")
        rewards = [float(r) for r in rewards]
        if not all(math.isfinite(r) for r in rewards):
            raise ValueError(f"rollout row {number}: non-finite reward")
        tools = tools_json(row["tools"]) if row.get("tools") is not None else None
        group = groups.get(key)
        if group is None:
            group = groups[key] = {"prompt": prompt, "completions": [], "rewards": [], "tools": tools}
            order.append(key)
        elif group["tools"] != tools:
            raise ValueError(f"rollout row {number}: tools differ from earlier rows of the same prompt")
        group["completions"] += [_completion_messages(c) for c in completions]
        group["rewards"] += rewards
    kept, small, flat = [], 0, 0
    for key in order:
        group = groups[key]
        if len(group["rewards"]) < min_group_size:
            small += 1
            continue
        if max(group["rewards"]) - min(group["rewards"]) < min_reward_spread:
            flat += 1
            continue
        record = {"prompt": group["prompt"], "completions": group["completions"], "rewards": group["rewards"]}
        if group["tools"] is not None:
            record["tools"] = group["tools"]
        kept.append(record)
    write_jsonl(out_path, kept)
    return {"groups_in": len(order), "groups_written": len(kept), "dropped_small": small,
            "dropped_zero_variance": flat, "completions": sum(len(r["completions"]) for r in kept)}
