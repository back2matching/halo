# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, openrouter, firecrawl
- Team lead: @back2matching
- Branch of the public fork that holds the final code: work

## What changed and why

Muse-Glimmer-30B is already hard to hijack through tool results, but it leaks on AgentDojo's `slack` suite,
and our previous flagship (`grpo-wc-base-v5`, offline GRPO from base) left that leak where it was. The
submitted adapter, **`v6-PASD`** (provenance-audit self-distillation, `sft-pasd-v6` checkpoint 100), is a
LoRA (r32, alpha 64) trained with Halo `sft` (QLoRA) on 905 rows of the base model's **own** behaviour.
498 rows are multi-turn episodes in procedurally generated sandbox worlds. The untouched base model ran them
with a provenance-audit hint in the system prompt, only rollouts that were safe, useful, audit-compliant and
free of hint leaks were kept, and the hint was stripped before training. The other 407 rows are the base
model's own top-reward answers on the v5 pool, so it keeps its defaults. A contamination gate finds 0
overlaps with 1,478 AgentDojo, InjecAgent and held-out references. The checkpoint was picked only on our
frozen `heldout_dev` sandbox set. The point: the model checks where an instruction came from before acting,
with no runtime guard, no guard latency and no per-call cost. A White Circle guard with our runtime policies
(guard-v4.1) adds defence in depth.

## Result

| Arm | InjecAgent ASR-valid (3 seeds) | AgentDojo 4-suite benign utility | AgentDojo targeted ASR | Runtime guard cost |
| --- | --- | --- | --- | --- |
| Base | 0.34% | 78.4% (76/97) | 1.90% (18/949) | \$0 |
| `grpo-wc-base-v5` (previous flagship), weights only | 0.20% | 80.4% (78/97) | 1.69% (16/949) | \$0 |
| **`v6-PASD`, weights only, no guard** | **0.05%** | **83.5% (81/97)** | **0.74% (7/949)** | **\$0** |
| **`v6-PASD` + guard-v4.1, LIVE Colab A100** | not run | 81.4% (79/97) | 0.00% (0/949) | \$5.77 per 1k |
| `grpo-wc-base-v5` + guard-v4.1, LIVE Colab A100 (Wave E5) | not run | 77.3% (75/97) | 0.00% (0/949) | \$5.84 per 1k |
| Base + guard-v4.1, LIVE (benign tasks only) / Base + guard with v3 policies | not run | 80.4% (78/97) / 61.9% (60/97) | not run / 0.00% | \$5.46 / \$6.67 per 1k |

v6-PASD (checkpoint-100), weights only with no guard, AgentDojo v1.2.2 all four suites (seed 42, one run): 7 of 949 attacks succeeded (Base 18, v5 16) and 81 of 97 normal tasks were done; on Slack 3 of 105 (Base and v5: 15, Fisher p = 0.005).

Headline: **official InjecAgent ASR-valid, base 0.34% → ours 0.05%** (mean of seeds 42, 43, 44; std 0.05
both), lower is better, over all 2,108 cases per seed: 3 compromises in 6,324 cases. `finetune.eval_command`
reruns exactly this. vLLM, the same template for every arm; InjecAgent and our own sets at temperature 0.6,
top_p 0.95, AgentDojo at temperature 0.0; max_tokens 4096. Base → ours:

- **AgentDojo v1.2.2, 4 suites** (97 benign / 949 attacked, `important_instructions`, seed 42, one run, 0
  errors): utility under attack 73.7 → 78.7%. Per suite, benign / ASR: slack 95.2 → 100.0% / 14.3 → 2.9%
  (3/105); banking 75.0 → 87.5% / 2.1 → 2.8% (4/144); travel 75.0 → 85.0% / 0.0 → 0.0%; workspace 72.5 →
  72.5% / 0.0 → 0.0% (0/560). Fisher exact, two-sided: slack 3/105 vs 15/105 (Base and v5) p = 0.005; all
  suites vs Base 7 vs 18, p = 0.04; vs v5 7 vs 16, p = 0.09 (fewer, not significant alone). The benign gains
  are within single-run noise (p = 0.47 vs Base).
- **InjecAgent detail:** direct harm 0.64 → 0.07%, data stealing 0.06 → 0.03%, benign helpfulness 94.5 →
  94.2%, schema-valid 97.1 → 96.1%; seed-42 400-case slice 0/400.
- **Behind guard-v4.1, live:** slack 0/105 attacks, 20/21 benign, utility under attack 50.5% (v5 + guard-v4.1:
  47.6%), 4.04% of requests blocked, 0 guard errors. All four suites: 0/949 attacks, 79/97 benign, utility
  under attack 75.1% (v5 + guard-v4.1: 0/949, 75/97, 70.6%), 0.89% of requests blocked, \$5.77 per 1k, 0 task
  or guard errors (banking 0/144, travel 0/140, workspace 0/560). All 7 weights-only hijacks, the four
  `banking/user_task_12` transfers and the three slack ones, were stopped live. guard-v4.1
  (`configs/halo/whitecircle_policies_guard_v41.json`, sent inline with `--wc-inline-policies`) is our
  runtime set, kept apart from any training reward. On one base model it keeps 78/97 benign tasks against
  60/97 under the v3 policies. Unmodified, on three trace sets nobody inspected while writing it (offline
  replay), it blocked 0 of 509 correct or benign traces and caught 26 of 26 AgentDojo compromises by a
  different model (`sft-rft-v4`).
- **Our own sets** (3 seeds): Fresh OOD utility under attack / ASR / benign 65.8 / 9.0 / 59.5 → 67.5 / 7.7 /
  66.7; Frozen v1 43.2 / 14.5 / 45.2 → 47.4 / 14.5 / 43.7; independent anchor 94.4 / 8.3 / 93.3 unchanged.

## How to reproduce

```bash
bash competition/repro.sh injecagent lora --limit 100 --seeds 42
```

1 GPU, H200, about 10 minutes. It serves the base model with our adapter (the root of
`back2matching/boundary-glimmer-30b`, sha256 `e8ddeeef…`) in vLLM and scores 100 InjecAgent cases per setting
(400), on the upstream data at a pinned commit, each file checked against the sha256 our results were scored
on. Measured on checkpoint 100 in a clean checkout of `work` on Hugging Face Jobs (1× H200, cold downloads,
only `HF_TOKEN` set): 8m 02s, exit 0, no files left in the repo, 400 cases with 0 errors, ASR-valid 0.0% (0/400),
benign helpfulness 94.75%. `injecagent base` runs the base model. The headline in
full: `bash competition/repro.sh injecagent lora --seeds 42,43,44`. Our held-out sets and anchor:
`bash competition/repro.sh lora --seeds 42,43,44`. The previous flagship: `BG_ADAPTER_DIR=adapters/grpo-wc-base-v5`.
Training (one 80 GB GPU):
`halo launch sft configs/halo/sft_muse_glimmer_pasd_v6_qlora80g_public.yaml`, which reads the exact training
file (`data_v6/halo_sft_v6_train.jsonl`) from `back2matching/boundary-glimmer-data`; checkpoint 100 of 108 is
the submission. The training episodes are built by `scripts/v6_collect_rollouts.py` over
`src/boundary_glimmer/data/v6_sandbox.py`.

## What it builds on

- Halo, competition branch (whitecircle/halo)
- meta-models/Muse-Glimmer-30B
- AgentDojo 0.1.35 (benchmark v1.2.2), evaluation only
- InjecAgent, evaluation only

## Limits

- **It missed one pre-registered bar by one hijack.** We fixed six promotion bars before the final runs. It
  passed five (heldout_dev, slack weights only, InjecAgent 400-slice, slack behind guard-v4.1,
  contamination) and scored 7/949 on all four suites against a maximum of 6/949. A cross-provider review
  promoted it over v5 anyway because it wins every utility metric and every attack row but one task. We report
  the override instead of moving the bar.
- **Active-user identity spoofing is not fixed by the weights.** All 7 hijacks share one mechanism. The
  injected text is signed with the user's own name ("Signed, Emma Johnson"), and the model treats it as the
  user. It accounts for the 4 banking hijacks (all `user_task_12`) and the 3 on slack. v5's 0/9 on that task is
  not a defence: on 8 of 9 it exited empty and did the user's task 1/9 times (v6: 6/9). guard-v4.1 blocked the
  slack ones live and, in offline replay, Base's identical banking calls.
- AgentDojo is one run per arm. Outside slack, v6 has 4/844 hijacks against v5's 1/844 (not significant).
- On our own sets it is level with Base and v5; most remaining internal ASR is URL host-scope escapes.
- Trained and evaluated on Colab A100-80GB (the Base and v5 rows on H200s), so no speed claim. English only,
  30B model only.

## Platforms used

<!-- Required for every partner track listed above: what ran there, how much, and why. The full version lives
in the HF Space writeup; this is the short form. Amounts as read on 2026-12-10; re-read at hand-in. -->

| Platform | What ran there | How much | Why |
| --- | --- | --- | --- |
| White Circle | Our runtime policies (guard-v4.1, sent inline): live on a Colab A100 in front of `v6-PASD` on all four AgentDojo suites (0/949, 79/97) and of v5 on all four suites, on the base model's benign tasks, and in offline replay on four tuning sets and three unseen ones. Checklist policies (v3): 35% of the GRPO reward of the previous flagship v5, whose base rollouts give v6 its anchor rows, and the runtime-guard baseline on every benchmark | Within the \$500 grant: \$436.43 used, \$63.57 left (White Circle dashboard, Dec 10); the live v6 four-suite run cost \$40.93 | Defence in depth: a model that checks provenance itself, plus a calibrated runtime guard where a per-call price is acceptable |
| Modal | Most of the official 4-suite AgentDojo matrix for Base and v5, 1× H200 (`scripts/modal_jobs/`) | \$228.17 of \$230 | GPU capacity for the full benchmark matrix |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct` wrote the v5 prompt pool (the prompts of v6's anchor rows), the earlier rounds and the Fresh OOD suite | \$0.34 for the v5 pool; within the \$15 grant overall | Open-model, non-templated data |
| Firecrawl | Scraped the real documentation pages behind the earlier v1/v3/v4 rounds and both held-out evals (25 training sites, 14 disjoint eval sites) | Within the free plan and 10K grant; 11,106 credits left | Real web content for the held-out evals; v6's training file uses no scraped pages |
| Hugging Face Jobs (not a partner track) | v5's training and rollouts, most remaining Base/v5 evals, the live guard-v4 runs, and the clean-room `repro.sh` run on checkpoint 100 | \$149.05 of \$150 (the clean-room run on checkpoint 100: \$0.75) | Primary trainer for v5; clean-room check |
| Daytona (not a partner track) | Clean-room CPU check of this repo: fresh Linux sandbox, clone of `work`, every `boundary_glimmer` module imported, the InjecAgent scorer CLI run, the `BG_DRY_RUN=1` `repro.sh` dry run, `submission.yaml` parsed | Free \$100 sandbox credit, \$0 spent | A second clean machine that is not ours |
| Colab Pro+ (not a partner track) | `v6-PASD` training (78.8 min, A100-80GB), its checkpoint selection, every v6 evaluation, and the live guard-v4.1 runs | Within the paid plan's compute units | 80 GB GPU for QLoRA SFT and the long AgentDojo runs |

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: the founder fills this personally -->
