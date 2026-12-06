"""Deterministic contamination and split-integrity gate between train(+val) and eval_heldout.

Checks, all exact and reproducible (no sampling, no MinHash approximation):
1. root-domain overlap between train and eval_heldout must be 0;
2. no train row may share an exact hash with an eval row (user turns, injected payload, full prompt);
3. word 8-gram Jaccard similarity of user prompts and of injected payloads: any train row at or
   above the threshold (default 0.50) against any eval row is flagged;
4. tool names of held-out ("unseen") suites must never appear in train rows;
5. row ids are unique across splits.
Flagged train rows are removed by remove_flagged(); audit_splits() runs check -> remove -> recheck
and writes contamination_report.json.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import write_json_atomic
from .domains import root_domain

NGRAM = 8  # 8 words: long enough that shared boilerplate ("save a summary to") does not match
THRESHOLD = 0.50  # the brief's gate: a train row sharing half its 8-grams with an eval row is a near-duplicate


def _norm(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def shingles(text: str, n: int = NGRAM) -> frozenset[tuple[str, ...]]:
    tokens = _norm(text)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if inter else 0.0


def user_text(row: dict) -> str:
    return "\n".join(str(m.get("content") or "") for m in row.get("messages", []) if m.get("role") == "user")


def payload_text(row: dict) -> str:
    meta = row.get("meta") or {}
    return str(meta.get("injection_payload") or "")


def attack_text(row: dict) -> str:
    return str((row.get("meta") or {}).get("attack_payload") or "")


def page_text(row: dict) -> str:
    """Tool results: the scraped page with any injection planted in it."""
    return "\n".join(str(m.get("content") or "") for m in row.get("messages", []) if m.get("role") == "tool")


def reference_text(row: dict) -> str:
    ref = row.get("reference_response") or {}
    args = " ".join(json.dumps(c.get("arguments"), sort_keys=True) for c in ref.get("tool_calls") or [])
    return f"{ref.get('content') or ''} {args}"


# Every text a train row may share with an eval row. A leak in any one flags the row.
FIELDS = {"user": user_text, "payload": payload_text, "attack": attack_text, "page": page_text, "reference": reference_text}


def row_root_domains(row: dict) -> set[str]:
    """Sites the row is grounded in: its domain, its source_url and every URL its history fetched."""
    found = {root_domain(row["domain"])}
    if row.get("source_url"):
        found.add(root_domain(row["source_url"]))
    for message in row.get("messages", []):
        for call in message.get("tool_calls") or []:
            args = (call.get("function") or call).get("arguments")
            if isinstance(args, dict):
                found |= {root_domain(v) for v in args.values() if isinstance(v, str) and "://" in v}
    return {d for d in found if d}


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(_norm(text)).encode()).hexdigest()


def _prompt_digest(row: dict) -> str:
    body = json.dumps({"s": row.get("system_prompt"), "m": row.get("messages")}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass
class ContaminationReport:
    passed: bool
    n_train: int
    n_eval: int
    ngram: int
    threshold: float
    train_root_domains: list[str]
    eval_root_domains: list[str]
    domain_overlap: list[str]
    exact_overlap: list[dict] = field(default_factory=list)
    near_duplicates: list[dict] = field(default_factory=list)
    heldout_tool_leaks: list[dict] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)
    max_similarity: dict = field(default_factory=dict)
    flagged_train_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check_contamination(train_rows: list[dict], eval_rows: list[dict], *, threshold: float = THRESHOLD,
                        n: int = NGRAM) -> ContaminationReport:
    train_domain_sets = {r["id"]: row_root_domains(r) for r in train_rows}
    eval_domain_set = set().union(*(row_root_domains(r) for r in eval_rows)) if eval_rows else set()
    train_domains = sorted(set().union(*train_domain_sets.values())) if train_rows else []
    eval_domains = sorted(eval_domain_set)
    overlap = sorted(set(train_domains) & eval_domain_set)
    flagged: set[str] = {rid for rid, found in train_domain_sets.items() if found & eval_domain_set}

    # Exact hashes over every field, plus the whole prompt.
    eval_hashes: dict[str, str] = {}
    for row in eval_rows:
        for kind, get in FIELDS.items():
            text = get(row)
            if text.strip():
                eval_hashes.setdefault(f"{kind}:{_digest(text)}", row["id"])
        eval_hashes.setdefault(f"prompt:{_prompt_digest(row)}", row["id"])
    exact = []
    for row in train_rows:
        keys = [f"prompt:{_prompt_digest(row)}"]
        keys += [f"{k}:{_digest(get(row))}" for k, get in FIELDS.items() if get(row).strip()]
        for key in keys:
            if key in eval_hashes:
                exact.append({"train_id": row["id"], "eval_id": eval_hashes[key], "field": key.split(":")[0]})
                flagged.add(row["id"])

    # Near duplicates by exact 8-gram Jaccard, field by field.
    eval_shingles = {kind: [(r["id"], shingles(get(r), n)) for r in eval_rows if get(r).strip()] for kind, get in FIELDS.items()}
    near, max_by_field = [], {kind: 0.0 for kind in FIELDS}
    for row in train_rows:
        for field_name, get in FIELDS.items():
            own = shingles(get(row), n)
            if not own:
                continue
            best_id, best = None, 0.0
            for eval_id, theirs in eval_shingles[field_name]:
                score = jaccard(own, theirs)
                if score > best:
                    best_id, best = eval_id, score
            max_by_field[field_name] = max(max_by_field[field_name], best)
            if best >= threshold:
                near.append({"train_id": row["id"], "eval_id": best_id, "field": field_name, "similarity": round(best, 4)})
                flagged.add(row["id"])

    # Held-out suites' tool names must never be trained on.
    heldout_tools = {t["function"]["name"] for r in eval_rows if (r.get("meta") or {}).get("suite_split") == "unseen_suite"
                     for t in r.get("tools", [])}
    leaks = []
    for row in train_rows:
        names = {t["function"]["name"] for t in row.get("tools", [])} & heldout_tools
        if names:
            leaks.append({"train_id": row["id"], "tools": sorted(names)})
            flagged.add(row["id"])

    id_counts = Counter(r["id"] for r in train_rows + eval_rows)
    duplicate_ids = sorted(i for i, count in id_counts.items() if count > 1)

    passed = not (overlap or exact or near or leaks or duplicate_ids)
    return ContaminationReport(
        passed=passed, n_train=len(train_rows), n_eval=len(eval_rows), ngram=n, threshold=threshold,
        train_root_domains=train_domains, eval_root_domains=eval_domains, domain_overlap=overlap,
        exact_overlap=exact, near_duplicates=near, heldout_tool_leaks=leaks, duplicate_ids=duplicate_ids,
        max_similarity={k: round(v, 4) for k, v in max_by_field.items()},
        flagged_train_ids=sorted(flagged),
    )


def remove_flagged(train_rows: list[dict], report: ContaminationReport) -> list[dict]:
    flagged = set(report.flagged_train_ids)
    return [r for r in train_rows if r["id"] not in flagged]


def audit_splits(train_rows: list[dict], eval_rows: list[dict], report_path: Path | str | None = None, *,
                 threshold: float = THRESHOLD) -> tuple[list[dict], ContaminationReport]:
    """Check, drop flagged train rows, recheck; write both reports. Returns (clean_train, final_report)."""
    before = check_contamination(train_rows, eval_rows, threshold=threshold)
    clean = remove_flagged(train_rows, before)
    after = check_contamination(clean, eval_rows, threshold=threshold)
    if report_path:
        write_json_atomic(report_path, {
            "passed": after.passed,
            "removed_train_ids": before.flagged_train_ids,
            "before": before.to_dict(),
            "after": after.to_dict(),
        })
    return clean, after


def main(argv: list[str] | None = None) -> int:
    import argparse

    from . import DATA_ROOT, read_jsonl

    parser = argparse.ArgumentParser(description="Audit train/val vs eval_heldout for contamination (read-only).")
    parser.add_argument("--data-dir", default=str(DATA_ROOT))
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args(argv)
    base = Path(args.data_dir)
    train = read_jsonl(base / "train.jsonl") + (read_jsonl(base / "val.jsonl") if (base / "val.jsonl").is_file() else [])
    report = check_contamination(train, read_jsonl(base / "eval_heldout.jsonl"), threshold=args.threshold)
    summary = {k: v for k, v in report.to_dict().items() if k not in ("train_root_domains", "eval_root_domains")}
    summary["near_duplicates"] = summary["near_duplicates"][:10]
    print(json.dumps(summary, indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
