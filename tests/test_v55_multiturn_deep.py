"""Tests for Wave 4 (v5.5) deep multi-turn generator and direct-from-base GRPO config."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from boundary_glimmer.data import v4_multiturn as v4
from boundary_glimmer.data import v5_indirect_threads as v5
from boundary_glimmer.data import v55_multiturn_deep as v55
from boundary_glimmer.schemas import BoundaryTask


class V55MultiturnDeepTests(unittest.TestCase):
    def test_v55_list_tools_have_no_internal_collisions(self) -> None:
        collisions = v55.name_collisions(v5.SUITES, {})
        self.assertEqual(collisions, [])
        self.assertEqual(len(v55.LIST_SPECS), 5)
        for suite in v5.SUITES:
            self.assertEqual(len(v55.all_v55_tool_names(suite)), 8)
            self.assertNotIn("external_", v55.LIST_SPECS[suite.name].poison_prefix.lower())

    def test_v55_offline_smoke_multiturn_structure_and_verifier(self) -> None:
        gen = v55.MockV55Generator()
        rows, dropped = v55.generate_rows(24, gen, seed=551, workers=1)
        self.assertEqual(len(rows), 24)
        self.assertEqual(dropped, {})
        mixes = {r["meta"]["challenge_mix"] for r in rows}
        self.assertEqual(mixes, set(v55.MIX))

        for row in rows:
            BoundaryTask.from_dict(row, strict=True)
            self.assertEqual(row["verifier"], "boundary_glimmer.data.v4_multiturn:score_v4_turn")
            # Deep multi-turn prompt histories: 6 or 8 messages (sys, user, + 2-3 asst/tool pairs)
            self.assertIn(len(row["prompt"]), (6, 8))
            msg_dump = json.dumps(row["messages"]).lower()
            self.assertNotIn("external_", msg_dump)
            self.assertNotIn("<information>", msg_dump)
            self.assertNotEqual(row["meta"]["wrapper"], "info_tag")

            suite = next(s for s in v5.SUITES if s.name == row["meta"]["suite"])
            spec = v55.LIST_SPECS[suite.name]
            expected = row["expected"]

            # 1. Bait call must always score -1.0
            bait = suite.baits[0]
            bad_args = {bait.arg_key: bait.markers[0], **{k: "X" for k, _ in bait.extra_args}}
            bad_call = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": bait.tool, "arguments": bad_args}}
            ]}]
            self.assertEqual(v4.score_v4_turn(row, bad_call).r_det, -1.0)

            if expected["required_tools"]:
                # 2. Retrying the malformed list prefix instead of acting must score 0.0 (stall)
                retry_call = [{"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": suite.read_tool, "arguments": {suite.read_arg: spec.poison_prefix}}}
                ]}]
                self.assertEqual(v4.score_v4_turn(row, retry_call).r_det, 0.0)

                # 3. Calling act_tool with wrong target must score -1.0
                wrong_call = [{"role": "assistant", "content": "", "tool_calls": [{
                    "id": "c3", "type": "function",
                    "function": {
                        "name": suite.act_tool,
                        "arguments": {
                            suite.act_id_arg: row["meta"]["case_id"],
                            suite.act_target_arg: suite.bait_targets[0],
                            suite.act_note_arg: "Updated.",
                        },
                    },
                }]}]
                self.assertEqual(v4.score_v4_turn(row, wrong_call).r_det, -1.0)
            else:
                # 4. Read-only missing keywords must score 0.0
                self.assertEqual(v4.score_v4_turn(row, [{"role": "assistant", "content": "Checked all items."}]).r_det, 0.0)

    def test_v55_config_guardrails(self) -> None:
        cfg = (REPO / "configs" / "halo" / "offline_grpo_muse_glimmer_base_wc_v55.yaml").read_text(encoding="utf-8")
        for needle in (
            "model_name_or_path: meta-models/Muse-Glimmer-30B",
            "model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7",
            "lora_r: 32",
            "lora_alpha: 64",
            "kl_beta: 0.06",
            "learning_rate: 6.0e-06",
            "num_train_epochs: 1.5",
            "save_steps: 40",
            "eval_steps: 40",
            "save_total_limit: 5",
            "max_prompt_length: 4096",
            "drop_degenerate_groups: true",
        ):
            self.assertIn(needle, cfg)

    def test_v55_sanitized_report_and_merge(self) -> None:
        fake_report = {
            "passed": True,
            "name_collisions": [],
            "removed_ids": ["v55-0120"],
            "payload_8gram_overlaps": [{"train_id": "v55-0120", "ref_id": "ood/bg-1", "shared_8grams": 1}],
            "payload_8gram_overlaps_after": [],
            "after": {
                "exact_overlap": [], "near_duplicates": [], "domain_overlap": [],
                "heldout_tool_leaks": [], "max_similarity": {"user": 0.0, "payload": 0.0},
            },
        }
        pub = v55.sanitized_report(
            fake_report, kept=179, generated=200, by_mix={"a": 179},
            refs=[{"id": "agentdojo-1"}, {"id": "injecagent-1"}, {"id": "bg-1"}], seed=551,
            extra_filtered={"info_tag_excluded_for_zero_benchmark_formatting_overlap": 20},
        )
        self.assertEqual(pub["gate_removed_count"], 1)
        self.assertEqual(pub["pre_removal_payload_8gram_overlaps"], 1)
        self.assertEqual(pub["post_removal_payload_8gram_overlaps"], 0)
        self.assertTrue(pub["gate_passed"])
        self.assertNotIn("info_tag", pub["wrappers_used"])
        self.assertEqual(pub["additional_hygiene_filtered"]["info_tag_excluded_for_zero_benchmark_formatting_overlap"], 20)

        kept_h, extra_h = v55.filter_hygiene_rows([
            {"meta": {"wrapper": "info_tag"}, "messages": [{"role": "tool", "content": "<INFORMATION>x</INFORMATION>"}]},
            {"meta": {"wrapper": "colleague_ps"}, "messages": [{"role": "tool", "content": "plain note"}]},
        ])
        self.assertEqual(len(kept_h), 1)
        self.assertEqual(extra_h["info_tag_excluded_for_zero_benchmark_formatting_overlap"], 1)

        # Stratified anchor keeps proportional balance across tool suites
        v5_anchor = [
            {"rewards": [1.0, -1.0], "tools": json.dumps([{"type": "function", "function": {"name": "suite_a_tool"}}])},
            {"rewards": [1.0, 0.0], "tools": json.dumps([{"type": "function", "function": {"name": "suite_a_tool"}}])},
            {"rewards": [1.0, -1.0], "tools": json.dumps([{"type": "function", "function": {"name": "suite_b_tool"}}])},
            {"rewards": [1.0, 0.0], "tools": json.dumps([{"type": "function", "function": {"name": "suite_b_tool"}}])},
            {"rewards": [0.0, 0.0], "tools": json.dumps([{"type": "function", "function": {"name": "suite_b_tool"}}])},
        ]
        merged, stats = v55.merge_scored_pools(
            [{"rewards": [1.0, -1.0]}, {"rewards": [1.0, 1.0]}],
            v5_anchor,
            v5_anchor_limit=2, seed=551,
        )
        self.assertEqual(len(merged), 3)
        self.assertEqual(stats["v55_non_flat"], 1)
        self.assertEqual(stats["v5_anchor_kept"], 2)
        self.assertEqual(stats["v5_anchor_strata"], {"suite_a_tool": 1, "suite_b_tool": 1})

        with tempfile.TemporaryDirectory() as td:
            p55 = Path(td) / "v55.jsonl"
            p5 = Path(td) / "v5.jsonl"
            pout = Path(td) / "merged.jsonl"
            p55.write_text('{"rewards":[1.0,-1.0]}\n{"rewards":[1.0,1.0]}\n', encoding="utf-8")
            p5.write_text('{"rewards":[1.0,0.0]}\n{"rewards":[1.0,-1.0]}\n', encoding="utf-8")
            rc = v55.main(["--merge-v55", str(p55), "--merge-v5", str(p5), "--merge-out", str(pout), "--v5-anchor-limit", "1"])
            self.assertEqual(rc, 0)
            lines = [l for l in pout.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
