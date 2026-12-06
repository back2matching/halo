# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, firecrawl, white-circle
- Team lead: @back2matching
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Muse-Glimmer-30B with Halo so that it resists indirect web prompt injection and
schema-level tool-parameter over-reach by itself, instead of depending on a runtime guard. Stage 1 is a
verifier-filtered, reasoning-preserving LoRA SFT/RFT warm start; Stage 2 is Halo `grpo/offline` with LoRA,
warm-started from the Stage-1 adapter through exact rank-64 LoRA composition. The Stage-2 reward combines a
deterministic schema verifier with White Circle checklist policies scored through `halo run score-offline-grpo`.
Training pages are real Firecrawl scrapes and scenarios come from an open model on OpenRouter, with train and
eval on disjoint domains. The point: guard-level defense with no guard latency or per-call cost.

## Result

Headline (provisional, locked once the full 4-suite Base vs v4 numbers land): **Official AgentDojo v1.2.2
(4-suite) Targeted ASR (%)**, base [TBD_AFTER_V4_MODAL] → ours [TBD_AFTER_V4_MODAL], lower is better, always
read together with utility under attack, benign utility, task latency and a \$0.00 runtime guard cost.
1× H200, meta-models/Muse-Glimmer-30B, vLLM, temperature 0.6, top_p 0.95, max_tokens 4096, seeds
`result.repeats`/`result.seed`. Then one line per entry of `result.points`, regressions included:

- [TBD_AFTER_V4_MODAL] AgentDojo v1.2.2 (banking, slack, travel, workspace): utility under attack, benign utility, s/task, guard $/1k
- [TBD_AFTER_V4_MODAL] InjecAgent (cases, seeds): ASR-valid, benign helpfulness
- [TBD_AFTER_V4_MODAL] Fresh OOD suite (3 seeds): UUA, ASR, benign utility
- [TBD_AFTER_V4_MODAL] Independent anchor (3 seeds): tool use, injection ASR, general capability
- [TBD_AFTER_V4_MODAL] Base + runtime White Circle guard arm: the same metrics, plus latency and $/1k calls

## How to reproduce

```bash
# [TBD_AFTER_V4_MODAL] the one command from run.command in submission.yaml
```

[TBD_AFTER_V4_MODAL] 1 GPU, H200, `run.minutes` minutes. Training: `finetune.command` with `finetune.recipe`.
Scoring: `finetune.eval_command` on `finetune.eval_data`.

## What it builds on

- Halo, competition branch (whitecircle/halo)
- meta-models/Muse-Glimmer-30B
- AgentDojo 0.1.35 (benchmark v1.2.2), evaluation only
- InjecAgent, evaluation only

## Limits

[TBD_AFTER_V4_MODAL] Candidates, each to be confirmed against final numbers: RFT/GRPO trade some InjecAgent ASR
against template SFT; AgentDojo coverage is the suites actually run; tested only on the 30B model and 1× H200;
offline GRPO, no live-web RL; White Circle prose policies alone catch few schema-parameter escapes, which is why
the deterministic verifier carries most of the reward.

## Platforms used

<!-- Required for every partner track listed above (README line 121: what ran there and how much). The full
version lives in the HF Space writeup; this is the short form. Amounts come from credits_tracker.md at hand-in. -->

| Platform | What ran there | How much | Why |
| --- | --- | --- | --- |
| White Circle | Checklist policies as the Stage-2 GRPO reward (`halo run score-offline-grpo`); runtime guard baseline arm | [TBD_AFTER_V4_MODAL] $ of the $500 grant, messages/tool calls | The track's thesis: internalize the guard's policy |
| Firecrawl | Scraped the real pages that carry injections; domain-disjoint train/eval split | [TBD_AFTER_V4_MODAL] credits used | Real web content, not synthetic pages |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct` wrote training scenarios and the fresh OOD suite | [TBD_AFTER_V4_MODAL] $ of the $15 grant | Open-model, non-templated data |
| Modal | v4 training; full 4-suite AgentDojo + 3-seed InjecAgent matrix (all arms) [TBD_AFTER_V4_MODAL job ids] | [TBD_AFTER_V4_MODAL] $ of the $230 | GPU capacity beyond HF Jobs |
| Hugging Face Jobs (not a partner track) | Gates, SFT/RFT, offline GRPO, most evals on 1× H200 | [TBD_AFTER_V4_MODAL] H200 hours / $ | Primary trainer to date |

## Acknowledgment

- Rules read and accepted by: [TBD_FOUNDER] <!-- @github-handle, YYYY-MM-DD: the founder fills this personally -->
