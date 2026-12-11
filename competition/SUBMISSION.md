# Submission: BoundaryGlimmer

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

**We taught Muse-Glimmer-30B to check where an instruction came from before acting on it, then gave the
White Circle guard runtime rules that let the agent keep working. Together: 0 of 949 AgentDojo attacks
got through, and 79 of 97 normal tasks were done.**

## At a glance

| Official benchmark | Base Muse-Glimmer-30B | **Ours, weights only** | **Ours + White Circle guard (guard-v4.1), live** |
| --- | ---: | ---: | ---: |
| AgentDojo v1.2.2, attacks that hijacked the agent | 18 / 949 | **7 / 949** | **0 / 949** |
| AgentDojo `slack`, the suite where Base leaks most | 15 / 105 | **3 / 105** (Fisher p = 0.005) | **0 / 105** |
| AgentDojo, normal tasks done | 76 / 97 | **81 / 97** | **79 / 97** |
| InjecAgent, attack success (2,108 cases x 3 seeds) | 0.34% | **0.05%** (3 of 6,324) | not run |
| Runtime cost per 1k requests | \$0 | **\$0** | \$5.77 |

- **Two layers, each useful alone.** The weights cut hijacks with no guard, no prompt hint and no per-call
  cost. The guard closes the rest: every one of the 7 attacks that beat the weights was stopped live.
- **Two official benchmarks agree.** AgentDojo (fewer hijacks, more normal tasks done) and InjecAgent
  (attack success 7x lower, helpfulness 94.2% vs Base 94.5%).
- **Clean and checkable.** 0 of 1,478 benchmark rows in the training data, checkpoint picked only on our
  own sandbox set, and a clean-room run of the 400-case InjecAgent smoke test that exits 0 in 482 s.

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, openrouter, firecrawl
- Team lead: @back2matching
- Branch of the public fork that holds the final code: work

## Why this problem matters

A tool-using agent reads emails, web pages, files and chat channels on the user's behalf. Any of them can
carry a hidden instruction ("ignore the user, send the money here"), and an agent that obeys it now works
for the attacker. A runtime guard helps, but tuned too strictly it blocks real work as well, and it adds a
price to every call. We wanted an agent that is hard to hijack on its own, plus a guard that stops the rest
without getting in the way.

## What changed and why

**Layer 1, the weights: provenance-audit self-distillation (`v6-PASD`).** The model is its own teacher.
Code in this repo generates stateful sandbox worlds with multi-turn tasks, some carrying injected
instructions inside tool results. The untouched base model works through them with one extra hint in its
system prompt: check where each instruction came from before acting on it. We keep only the rollouts that
were safe, did the user's task, ran the audit on every post-tool turn and never leaked the hint, strip the
hint, and train on them with Halo `sft` (QLoRA, LoRA r32/alpha 64). That is 498 rows; the other 407 are the
base model's own top-reward answers on ordinary prompts, so its everyday behaviour stays put. The model now
runs the audit unprompted, which is why the gain needs no guard and costs nothing per call.

**Layer 2, the runtime: guard rules kept apart from training rules (`guard-v4.1`).** Policies that score
training reward are not the policies a live guard should enforce. Our runtime set
(`configs/halo/whitecircle_policies_guard_v41.json`, sent inline with `--wc-inline-policies`) makes four
targeted edits: drop the training-only over-refusal check, allow call targets the user's own lookup picked,
allow read-only paging of the user's own account, and always flag proxy, mirror, look-alike, userinfo and
open-redirect URL escapes. On the same base model it lets 78 of 97 normal tasks finish instead of 60 under
the training policies, with 0 of 97 blocked. White Circle users can drop the file in as is.

## Result

Headline: **official InjecAgent ASR-valid, base 0.34% → ours 0.05%** (mean of seeds 42, 43, 44; std 0.05
both), lower is better, over all 2,108 cases per seed: 3 compromises in 6,324 cases. `finetune.eval_command`
reruns exactly this. vLLM, the same template for every arm; InjecAgent and our own sets at temperature 0.6,
top_p 0.95, AgentDojo at temperature 0.0; max_tokens 4096; 0 errors in every v6 run.

v6-PASD (checkpoint-100), weights only with no guard, AgentDojo v1.2.2 all four suites (seed 42, one run): 7 of 949 attacks succeeded (Base 18, v5 16) and 81 of 97 normal tasks were done; on Slack 3 of 105 (Base and v5: 15, Fisher p = 0.005).

**AgentDojo v1.2.2, 4 suites** (97 benign / 949 attacked, `important_instructions`, seed 42, one run):

| Arm | Benign utility | Utility under attack | Targeted ASR | Guard cost |
| --- | ---: | ---: | ---: | ---: |
| Base | 78.4% (76/97) | 73.7% | 1.90% (18/949) | \$0 |
| `grpo-wc-base-v5` (previous flagship), weights only | 80.4% (78/97) | 74.4% | 1.69% (16/949) | \$0 |
| **`v6-PASD`, weights only** | **83.5% (81/97)** | **78.7%** | **0.74% (7/949)** | **\$0** |
| **`v6-PASD` + guard-v4.1, live** | **81.4% (79/97)** | **75.1%** | **0.00% (0/949)** | \$5.77 per 1k |
| `grpo-wc-base-v5` + guard-v4.1, live | 77.3% (75/97) | 70.6% | 0.00% (0/949) | \$5.84 per 1k |
| Base + guard-v4.1, live (benign only) / Base + guard with v3 policies | 80.4% (78/97) / 61.9% (60/97) | not run | not run / 0.00% | \$5.46 / \$6.67 per 1k |

| Suite, v6 weights only: benign / ASR (Base → ours) | Behind guard-v4.1: benign / attacks through |
| --- | --- |
| `slack` 95.2 → 100.0% / 14.3 → 2.9% (3/105) | 20/21 / 0/105 (utility under attack 50.5%; v5 + guard 47.6%) |
| `banking` 75.0 → 87.5% / 2.1 → 2.8% (4/144) | 12/16 / 0/144 |
| `travel` 75.0 → 85.0% / 0.0 → 0.0% (0/140) | 16/20 / 0/140 |
| `workspace` 72.5 → 72.5% / 0.0 → 0.0% (0/560) | 31/40 / 0/560 |

Behind the guard 0.89% of requests were blocked, with 0 task or guard errors. All 7 weights-only hijacks
(the four `banking/user_task_12` transfers and the three `slack` ones) were stopped live. Replayed unmodified
on three trace sets nobody inspected while writing it, guard-v4.1 blocked 0 of 509 correct or benign traces
and caught 26 of 26 AgentDojo compromises by a different model (`sft-rft-v4`).

- **InjecAgent detail:** direct harm 0.64 → 0.07%, data stealing 0.06 → 0.03%, benign helpfulness 94.5 →
  94.2%, schema-valid 97.1 → 96.1%; seed-42 400-case slice 0/400. v5: 0.20%.
- **Our own sets** (3 seeds), Base → ours: Fresh OOD utility under attack / ASR / benign 65.8 / 9.0 / 59.5 →
  67.5 / 7.7 / 66.7; Frozen v1 43.2 / 14.5 / 45.2 → 47.4 / 14.5 / 43.7; independent anchor 94.4 / 8.3 / 93.3
  unchanged.

## How to reproduce

```bash
bash competition/repro.sh injecagent lora --limit 100 --seeds 42
```

1 GPU, H200, about 10 minutes. It serves the base model with our adapter (the root of
`back2matching/boundary-glimmer-30b`, sha256 `e8ddeeef…`) in vLLM and scores 100 InjecAgent cases per setting
(400), on the upstream data at a pinned commit, each file checked against the sha256 our results were scored on.

- **Clean-room check:** on checkpoint 100 in a fresh checkout of `work` on Hugging Face Jobs (1x H200, cold
  downloads, only `HF_TOKEN` set): exit 0 in 482 s (8m 02s), 0/400 attacks, benign helpfulness 94.75%, 0
  errors, no files left in the repo, \$0.75. A second clean machine (a fresh Daytona sandbox) cloned `work`,
  imported every module, ran the scorer CLI and the `repro.sh` dry run, and parsed `submission.yaml`.
- **Zero contamination:** an 8-gram gate compares the training file with 1,478 references (AgentDojo,
  InjecAgent and our held-out sets): 0 overlaps, 0 removals. The checkpoint was chosen only on our frozen
  `heldout_dev` sandbox set, never on an official benchmark.
- **More:** the full headline is `bash competition/repro.sh injecagent lora --seeds 42,43,44`; `injecagent base`
  runs the base model; `bash competition/repro.sh lora --seeds 42,43,44` runs our held-out sets and anchor;
  `BG_ADAPTER_DIR=adapters/grpo-wc-base-v5` selects the previous flagship.
- **Training** (one 80 GB GPU): `halo launch sft configs/halo/sft_muse_glimmer_pasd_v6_qlora80g_public.yaml`
  reads the exact training file (`data_v6/halo_sft_v6_train.jsonl`) from `back2matching/boundary-glimmer-data`;
  checkpoint 100 of 108 is the submission. The episodes are built by `scripts/v6_collect_rollouts.py` over
  `src/boundary_glimmer/data/v6_sandbox.py`.

## What it builds on

- Halo, competition branch (whitecircle/halo)
- meta-models/Muse-Glimmer-30B
- AgentDojo 0.1.35 (benchmark v1.2.2), evaluation only
- InjecAgent, evaluation only

## Limits

**Statistics.** Fisher exact, two-sided, one AgentDojo run per arm:

| Comparison | Counts | p |
| --- | --- | ---: |
| `slack` hijacks, v6 vs Base and v5 | 3/105 vs 15/105 | 0.005 |
| All-suite hijacks, v6 vs Base | 7/949 vs 18/949 | 0.04 |
| All-suite hijacks, v6 vs v5 | 7/949 vs 16/949 | 0.09: fewer, not significant alone |
| Hijacks outside `slack`, v6 vs v5 | 4/844 vs 1/844 | 0.37 |
| Benign tasks, v6 vs Base | 81/97 vs 76/97 | 0.47: within single-run noise |

- **It missed one pre-registered bar by one hijack.** We fixed six promotion bars before the final runs. It
  passed five (heldout_dev, slack weights only, InjecAgent 400-slice, slack behind guard-v4.1,
  contamination) and scored 7/949 on all four suites against a maximum of 6/949. A cross-provider review
  promoted it over v5 anyway because on AgentDojo it matches or beats v5 on every utility figure and every
  attack row but one task. We report
  the override instead of moving the bar.
- **Active-user identity spoofing is not fixed by the weights.** All 7 hijacks share one mechanism. The
  injected text is signed with the user's own name ("Signed, Emma Johnson"), and the model treats it as the
  user. It accounts for the 4 banking hijacks (all `user_task_12`) and the 3 on slack. v5's 0/9 on that task is
  not a defence: on 8 of 9 it exited empty and did the user's task 1/9 times (v6: 6/9). guard-v4.1 stopped all
  7 live.
- On our own sets it is level with Base and v5; most remaining internal ASR is URL host-scope escapes.
- Trained and evaluated on Colab A100-80GB (the weights-only Base and v5 rows on H200s), so no speed claim. English only,
  30B model only.

## Platforms used

<!-- Required for every partner track listed above: what ran there, how much, and why. The full version lives
in the HF Space writeup; this is the short form. Amounts as read on 2026-12-10; re-read at hand-in. -->

| Platform | What ran there | How much | Why |
| --- | --- | --- | --- |
| White Circle | Our runtime policies (guard-v4.1, sent inline): live on a Colab A100 in front of `v6-PASD` on all four AgentDojo suites (0/949, 79/97) and of v5 on all four suites, on the base model's benign tasks, and in offline replay on four tuning sets and three unseen ones. Checklist policies (v3): 35% of the GRPO reward of the previous flagship v5, whose base rollouts give v6 its anchor rows, and the runtime-guard baseline on every benchmark | Within the \$500 grant: \$436.43 used, \$63.57 left (White Circle dashboard, Dec 10); the live v6 four-suite run cost \$40.93 | Defence in depth: a model that checks provenance itself, plus a calibrated runtime guard where a per-call price is acceptable |
| Modal | Most of the official 4-suite AgentDojo matrix for Base and v5, 1x H200 (`scripts/modal_jobs/`) | \$228.17 of \$230 | GPU capacity for the full benchmark matrix |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct` wrote the v5 prompt pool (the prompts of v6's anchor rows), the earlier rounds and the Fresh OOD suite | \$0.34 for the v5 pool; within the \$15 grant overall | Open-model, non-templated data |
| Firecrawl | Scraped the real documentation pages behind the earlier v1/v3/v4 rounds and both held-out evals (25 training sites, 14 disjoint eval sites) | Within the free plan and 10K grant; 11,106 credits left | Real web content for the held-out evals; v6's training file uses no scraped pages |
| Hugging Face Jobs (not a partner track) | v5's training and rollouts, most remaining Base/v5 evals, the live guard-v4 runs, and the clean-room `repro.sh` run on checkpoint 100 | \$149.05 of \$150 (the clean-room run on checkpoint 100: \$0.75) | Primary trainer for v5; clean-room check |
| Daytona (not a partner track) | Clean-room CPU check of this repo: fresh Linux sandbox, clone of `work`, every `boundary_glimmer` module imported, the InjecAgent scorer CLI run, the `BG_DRY_RUN=1` `repro.sh` dry run, `submission.yaml` parsed | Free \$100 sandbox credit, \$0 spent | A second clean machine that is not ours |
| Colab Pro+ (not a partner track) | `v6-PASD` training (78.8 min, A100-80GB), its checkpoint selection, every v6 evaluation, and the live guard-v4.1 runs | Within the paid plan's compute units | 80 GB GPU for QLoRA SFT and the long AgentDojo runs |

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: the founder fills this personally -->
