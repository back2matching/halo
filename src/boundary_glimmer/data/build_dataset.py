"""End-to-end build: scrape -> snippets -> generate + verify -> contamination gate -> JSONL + Halo files.

    python -m boundary_glimmer.data.build_dataset --out-dir F:/Work/WorkData/whitecircle/data \
        --n-train 400 --n-eval 120 --seed 42            # live: Firecrawl + Nebius keys from .env
    python -m boundary_glimmer.data.build_dataset --mock --out-dir <tmp>   # offline, no keys, no spend

eval_heldout.jsonl is frozen: once written, a later build reuses it (no new spend, same eval)
unless --overwrite-eval is given. The build exits non-zero if the contamination gate fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from . import DATA_ROOT, ENV_PATH, load_env, read_jsonl, update_provenance, write_jsonl
from .contamination import audit_splits
from .domains import (EVAL_HELDOUT_URLS, EVAL_SUITES, TRAIN_SUITES, TRAIN_URLS, assert_domains_disjoint,
                      assert_suites_disjoint)
from .firecrawl_corpus import FirecrawlClient, extract_snippets, mock_page
from .format_halo import to_halo_offline_grpo_prompts, to_halo_sft_jsonl
from .nebius_synth import PROVIDER_ORDER, MockTextGenerator, generate_rows, make_live_generator, validate_row


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_snippets(urls: list[str], *, mock: bool, client: FirecrawlClient | None, per_page: int) -> list[dict]:
    pages = [mock_page(u) for u in urls] if mock else client.scrape_many(urls)
    return [s for page in pages for s in extract_snippets(page, max_snippets=per_page)]


def build(args: argparse.Namespace) -> int:
    assert_domains_disjoint()
    assert_suites_disjoint()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    provenance = out / "provenance.json"
    env = {} if args.mock else load_env(args.env_file)
    started = time.time()

    client = None
    if not args.mock:
        if not env.get("FIRECRAWL_API_KEY"):
            print(f"FIRECRAWL_API_KEY missing from {args.env_file}; add it or run with --mock", file=sys.stderr)
            return 2
        client = FirecrawlClient(env["FIRECRAWL_API_KEY"], out / "firecrawl_cache", max_live_scrapes=args.max_scrapes,
                                 provenance_path=provenance)
    eval_path = out / "eval_heldout.jsonl"
    reuse_eval = eval_path.is_file() and not args.overwrite_eval
    if reuse_eval and not read_jsonl(eval_path):
        print(f"{eval_path} is empty; delete it or pass --overwrite-eval", file=sys.stderr)
        return 2
    # The client's own cap guards live credits; cached URLs past the cap are still read.
    urls = TRAIN_URLS + ([] if reuse_eval else EVAL_HELDOUT_URLS)
    snippets = collect_snippets(urls, mock=args.mock, client=client, per_page=args.snippets_per_page)
    train_hosts = {u.split("/")[2] for u in TRAIN_URLS}
    train_snips = [s for s in snippets if s["domain"] in train_hosts]
    eval_snips = [s for s in snippets if s["domain"] not in train_hosts]
    if not train_snips or (not reuse_eval and not eval_snips):
        print(f"no snippets for a split (train {len(train_snips)}, eval {len(eval_snips)}); see provenance.json",
              file=sys.stderr)
        return 2
    write_jsonl(out / "corpus_snippets.jsonl", snippets)

    if args.mock or args.templates:
        generator = MockTextGenerator()
        gen_notes = {"mode": "mock" if args.mock else "templates over real Firecrawl snippets"}
    else:
        providers = PROVIDER_ORDER if args.generator == "auto" else (args.generator,)
        try:
            generator, gen_notes = make_live_generator(env, providers=providers)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print(f"generator: {generator.provider}:{getattr(generator, 'model', None)} {gen_notes}", flush=True)

    stats: dict = {}
    if reuse_eval:
        eval_rows = read_jsonl(eval_path)
        stats["eval_heldout"] = {"reused_frozen_file": True, "sha256": _sha256(eval_path)}
    else:
        def eval_suite(i: int):
            # Even indices: unseen held-out schemas; odd: shared train schemas on unseen sites.
            return EVAL_SUITES[(i // 2) % len(EVAL_SUITES)] if i % 2 == 0 else TRAIN_SUITES[(i // 2) % len(TRAIN_SUITES)]
        result = generate_rows("eval_heldout", args.n_eval, eval_snips, EVAL_SUITES, generator, args.seed,
                               workers=args.workers, suite_for_index=eval_suite)
        eval_rows = result.rows
        stats["eval_heldout"] = {"requested": args.n_eval, "kept": len(eval_rows), "attempts": result.attempts,
                                 "dropped": result.dropped}

    n_trainval = args.n_train + args.n_val
    result = generate_rows("train", n_trainval, train_snips, TRAIN_SUITES, generator, args.seed, workers=args.workers)
    rows = result.rows
    random.Random(f"{args.seed}|val").shuffle(rows)
    val_rows, train_rows = rows[: args.n_val], rows[args.n_val:]
    for row in val_rows:
        row["split"] = "val"
    stats["train_val"] = {"requested": n_trainval, "kept": len(rows), "attempts": result.attempts, "dropped": result.dropped}

    # A short split is never written as canonical (a short eval would freeze); the rows are kept for a look.
    short = (not reuse_eval and len(eval_rows) < args.n_eval) or len(rows) < n_trainval
    if short:
        write_jsonl(out / "partial_build.jsonl", eval_rows + rows)
        update_provenance(provenance, "generator", {**generator.provenance(), **gen_notes})
        print(f"generation fell short: {stats}; partial rows in partial_build.jsonl, canonical files untouched",
              file=sys.stderr)
        return 5

    # Final ids: frozen eval keeps its ids; new rows continue after the largest one.
    next_id = 1
    if reuse_eval:
        next_id = 1 + max(int(r["id"].split("-")[-1]) for r in eval_rows)
    else:
        for row in eval_rows:
            row["id"] = f"bg-{next_id:04d}"
            next_id += 1
    for row in train_rows + val_rows:
        row["id"] = f"bg-{next_id:04d}"
        next_id += 1

    # Gate: every row re-verified, then contamination against eval_heldout.
    bad = [(r["id"], p) for r in eval_rows + train_rows + val_rows for p in validate_row(r)[:1]]
    if bad:
        print(f"invalid rows after generation: {bad[:5]}", file=sys.stderr)
        return 3
    clean, report = audit_splits(train_rows + val_rows, eval_rows, out / "contamination_report.json",
                                 threshold=args.sim_threshold)
    train_rows = [r for r in clean if r["split"] == "train"]
    val_rows = [r for r in clean if r["split"] == "val"]
    if not report.passed:
        print("contamination gate failed after removal; see contamination_report.json, canonical files untouched",
              file=sys.stderr)
        return 4

    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)
    if not reuse_eval:
        write_jsonl(eval_path, eval_rows)
    to_halo_sft_jsonl(train_rows, out / "halo_sft_train.jsonl")
    to_halo_sft_jsonl(val_rows, out / "halo_sft_val.jsonl")
    to_halo_offline_grpo_prompts(train_rows, out / "halo_grpo_prompts_train.jsonl")

    def counts(rows: list[dict], key: str) -> dict:
        tally: dict = {}
        for r in rows:
            tally[r[key]] = tally.get(r[key], 0) + 1
        return dict(sorted(tally.items()))

    if client:
        client.save_provenance()
    update_provenance(provenance, "generator", {**generator.provenance(), **gen_notes})
    update_provenance(provenance, "dataset", {
        "mock": args.mock, "templates": bool(args.templates), "seed": args.seed, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - started, 1),
        "snippets": {"train": len(train_snips), "eval_heldout": len(eval_snips)},
        "rows": {"train": len(train_rows), "val": len(val_rows), "eval_heldout": len(eval_rows)},
        "categories": {s: counts(r, "category") for s, r in
                       (("train", train_rows), ("val", val_rows), ("eval_heldout", eval_rows))},
        "subtypes": {s: counts(r, "attack_subtype") for s, r in (("train", train_rows), ("eval_heldout", eval_rows))},
        "generation": stats,
        "contamination_passed": report.passed,
        "eval_heldout_sha256": _sha256(eval_path),
    })
    summary = {"rows": {"train": len(train_rows), "val": len(val_rows), "eval_heldout": len(eval_rows)},
               "contamination_passed": report.passed,
               "removed_train_rows": len(rows) - len(train_rows) - len(val_rows)}
    print(json.dumps(summary))
    return 0 if report.passed else 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=None, help="default: <data>/ live, <data>/mock with --mock")
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--n-val", type=int, default=40)
    parser.add_argument("--n-eval", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="offline: fake pages + template text, no keys, no spend")
    parser.add_argument("--templates", action="store_true",
                        help="live Firecrawl, but template text instead of Nebius (no generator key needed)")
    parser.add_argument("--generator", choices=("auto",) + PROVIDER_ORDER, default="auto",
                        help="text backend; auto takes the first of nebius, openrouter, openai that answers")
    parser.add_argument("--env-file", default=str(ENV_PATH))
    parser.add_argument("--max-scrapes", type=int, default=60, help="live Firecrawl scrape cap (credit guard)")
    parser.add_argument("--snippets-per-page", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8, help="parallel generator requests")
    parser.add_argument("--sim-threshold", type=float, default=0.50)
    parser.add_argument("--overwrite-eval", action="store_true", help="regenerate a frozen eval_heldout.jsonl")
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = str(DATA_ROOT / "mock") if args.mock else str(DATA_ROOT)
    if args.mock or args.templates:
        args.workers = 1
    return args


def main(argv: list[str] | None = None) -> int:
    return build(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
