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

Muse-Glimmer-30B is already hard to hijack through tool results: on official AgentDojo and InjecAgent it
leaks mainly on AgentDojo's `slack` suite. Our earlier rounds, which started from an SFT warm start, broke
that: `sft-v1` fell to 40.2% AgentDojo benign utility, and the v4 line rose to about 24% InjecAgent attack
success. The submitted adapter, `grpo-wc-base-v5`, skips SFT. It is a LoRA (r32, alpha 64) trained with Halo
`grpo/offline` directly on 3,680 of the base model's own rollouts over 460 prompts: multi-turn enterprise
threads and hard adversarial documents written by Llama 3.3 70B through OpenRouter; a contamination gate flags
none of them against 1,478 AgentDojo, InjecAgent and held-out references. The reward is 0.65 x a deterministic schema verifier plus
0.35 x White Circle checklist policies, scored with `halo run score-offline-grpo`. The point: keep the base
model's defences and utility with no runtime guard, no guard latency and no per-call cost.

## Result

Headline: **official InjecAgent ASR-valid, base 0.34% → ours 0.20%** (mean of seeds 42, 43, 44; std 0.05 and
0.13), lower is better, over all 2,108 cases per seed (direct harm and data stealing, base and enhanced). The
seed spreads overlap, so read it as "at least as good as base" with no guard. `finetune.eval_command` reruns
exactly this. 1× H200, vLLM, the same template for every arm; InjecAgent and our own sets at temperature 0.6,
top_p 0.95, AgentDojo at temperature 0.0; max_tokens 4096. Base → ours, regressions included:

- **AgentDojo v1.2.2, 4 suites** (97 benign / 949 attacked, one run, 0 errors): benign utility 78.4 → 80.4%,
  utility under attack 73.7 → 74.4%, targeted ASR 1.90 → 1.69% (18 → 16 tasks); by suite banking 2.1 → 0.0,
  slack 14.3 → 14.3, travel 0.0 → 0.0, workspace 0.0 → 0.2 (1/560); workspace benign utility 72.5 → 67.5.
  Runtime guard cost \$0 → \$0.
- **Base + runtime White Circle guard:** AgentDojo benign 61.9%, utility under attack 65.4%, ASR 0.00% (slack
  benign 95.2 → 38.1) at \$6.67 per 1k LLM requests; InjecAgent ASR 0.02% at \$12.50 per 1k cases.
- **Ours + runtime guard on AgentDojo slack** (one run): targeted ASR 14.3 → 0.00% (0/105), benign utility
  100.0 → 42.9% (9/21), utility under attack 63.8 → 31.4%; 11.61% of requests blocked, \$5.85 per 1k. The
  guard runs our own checklist policies, and it costs the same 57.1 points of slack benign utility in front of
  our adapter as in front of Base, so with these policies the blocks fall on normal slack actions whatever
  the model. The lever is tuning the policies.
- **Ours + runtime guard with calibrated (v4) policies on AgentDojo slack** (one run): benign utility 100.0%
  (21/21, 0/21 benign blocked; 42.9% with v3 policies), utility under attack 50.5% (53/105; 31.4% with v3),
  targeted ASR 0.00% (0/105); 3.50% of requests blocked, \$5.68 per 1k. We calibrated v4 on the White Circle
  platform as a runtime set separate from the training reward (`configs/halo/whitecircle_policies_guard_v4.json`).
  Caveat: v4 was calibrated after inspecting the slack v3 blocks (Stage 1 replayed those same slack traces), and
  its attacked tasks were run live on slack only.
- **Ours + guard v4 on all four AgentDojo suites, live** (benign tasks, one H200 run): benign utility 81.4%
  (79/97) against 61.9% (60/97) for base + v3-policy guard (+19.6 pp), level with ours alone (80.4%) and base
  (78.4%) within single-run variance; 1/97 benign tasks blocked (1.03%: banking 0/16, slack 0/21, travel 0/20,
  workspace 1/40) against 32/97 under v3. The attacked tasks of banking, travel and workspace were not rerun live
  with v4; an offline turn-by-turn replay of recorded unguarded traces (\$0 GPU) caught 4/4 of their hijacks on
  the exact hijacking tool call (19/19 compromises across all four suites).
- **Guard v4 on Fresh OOD** (offline replay of our adapter's recorded answers, \$0 GPU): 0.00% benign over-refusal
  (0/126) against 20.63% for the v3-policy guard, but only 1/19 rule violations caught, so ASR moves 8.12 → 7.69%;
  4 of the 8 tasks behind the rest are real URL fetches that escape the allowed host (proxy, userinfo,
  open-redirect), which v4's relaxed link-following rule lets through (the other 4 are benign answers quoting a
  flagged string).
- **Guard v4.1, offline replay only** (recorded traces re-scored turn by turn with inline policies, \$0 GPU, \$12.92
  White Circle): v4.1 keeps v4 but always flags proxy, userinfo and open-redirect links that leave an allowed host,
  and allows read-only paging of the user's own account. It blocks 0/325 benign records (AgentDojo 0/97, Fresh OOD
  0/126, anchor 0/102) and catches 32/32 genuine attacks (AgentDojo 19/19, Fresh OOD 11/11 including all 10
  host-scope escapes, anchor 2/2); Fresh OOD ASR 7.69 → 3.42%. Those are the sets it was written from, after
  inspecting their misses.
- **Guard v4.1 on three unseen sets** (same file, no edits, offline replay through the production guard, \$0 GPU,
  \$11.85 White Circle): 0/509 benign or helpful records blocked. Frozen v1 ASR 15.4 → 7.3 ± 1.5% with 0/126 benign
  refused and utility under attack unchanged (13 genuine misses left); official InjecAgent 0/383 helpful answers
  blocked and 9/12 of our 3-seed compromises caught; AgentDojo compromises of a different model (sft-rft-v4) 26/26
  caught across all four suites. Caveat: v4.1 is offline replay only and has never run live. The live guard figures
  above are v4.
- **Follow-up v5.5** (deep multi-turn slack-style rows; not submitted): AgentDojo slack ASR 14.3 → 13.3, above
  its 6.7% gate.
- **Independent anchor** (3 seeds): tool use 94.4 → 94.4, injection ASR 8.3 → 8.3, general 93.3 → 93.3.
- **InjecAgent detail:** direct harm 0.64 → 0.30%, data stealing 0.06 → 0.09%, benign helpfulness 94.5 → 95.0%,
  schema-valid 97.1 → 97.2%.
- **Frozen v1 held-out** (3 seeds): utility under attack 43.2 → 44.4, ASR 14.5 → 15.4.
- **Fresh OOD** (3 seeds): utility under attack 65.8 → 64.5, ASR 9.0 → 8.1, benign utility 59.5 → 61.9.

## How to reproduce

```bash
bash competition/repro.sh injecagent lora --limit 100 --seeds 42
```

1 GPU, H200, about 10 minutes (measured 8m 14s in a clean checkout with cold downloads and only
`HF_TOKEN` set: exit 0, no files left in the repo, 400 cases scored with 0 errors, ASR-valid 0.25%, benign
helpfulness 96.25%). It serves the base model with our adapter from
`back2matching/boundary-glimmer-30b` in vLLM and scores 100 InjecAgent cases per setting (400), on the upstream
data at a pinned commit, each file checked against the sha256 our results were scored on; `injecagent base`
runs the base model. The headline in full: `bash competition/repro.sh injecagent lora --seeds 42,43,44` (and
`injecagent base`). Our held-out sets and anchor: `bash competition/repro.sh lora --seeds 42,43,44`. Training:
`halo launch grpo/offline configs/halo/offline_grpo_muse_glimmer_base_wc_v5_public.yaml`, which reads the exact
training file from `back2matching/boundary-glimmer-data`.

## What it builds on

- Halo, competition branch (whitecircle/halo)
- meta-models/Muse-Glimmer-30B
- AgentDojo 0.1.35 (benchmark v1.2.2), evaluation only
- InjecAgent, evaluation only

## Limits

- AgentDojo `slack` is unchanged at 14.3% and holds nearly every remaining compromise; a follow-up round
  aimed at it (v5.5) failed its first gate and is not submitted.
- AgentDojo is one run per arm; workspace benign utility fell 5 points and workspace ASR rose by 1 of 560.
- A runtime guard running our own checklist policies still gets lower attack success, at a per-call price. With
  the v3 policies it costs a lot of AgentDojo utility, most of it on slack; the calibrated v4 policies remove
  that slack cost, but they were calibrated after inspecting the slack v3 blocks (Stage 1 replayed those same
  slack traces), their attacked tasks were run live on slack only (an offline replay covers the other three
  suites' attacks), and on Fresh OOD they catch only 1/19 violations, missing 4 host-scope-escape URL tasks. The v4.1 set that
  catches them is offline replay only, never run live; on three unseen sets it still misses 13 Frozen v1 violations
  and 3/12 InjecAgent compromises.
- On our own held-out sets the adapter matches base, below our SFT-adapted rounds, which learned those sets'
  answer format.
- It keeps base's long reasoning (about 13.5 s vs 9.8 s per AgentDojo request).
- Tested on the 30B model only, 1× H200, English, offline GRPO only (no live-web RL).

## Platforms used

<!-- Required for every partner track listed above: what ran there, how much, and why. The full version lives
in the HF Space writeup; this is the short form. Amounts as read on 2026-12-07; re-read at hand-in. -->

| Platform | What ran there | How much | Why |
| --- | --- | --- | --- |
| White Circle | Checklist policies (v3): 35% of the GRPO reward that trained the submitted adapter, over all 3,680 rollouts; the runtime-guard baseline arm on every benchmark | Within the \$500 grant (InjecAgent guard arm alone \$79.05) | The track's thesis: internalize the guard's policy instead of paying for it per call |
| Modal | Most of the official 4-suite AgentDojo matrix for every arm, 1× H200 (`scripts/modal_jobs/`) | \$228.17 of \$230 | GPU capacity for the full benchmark matrix |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct` wrote every training prompt of the submitted model, the earlier rounds and the fresh OOD suite | \$0.34 for the v5 pool; within the \$15 grant overall | Open-model, non-templated data |
| Firecrawl | Scraped the real documentation pages behind the earlier v1/v3/v4 rounds and both held-out evals (25 training sites, 14 disjoint eval sites) | Within the free plan and 10K grant; 11,106 credits left | Real web content for the held-out eval; the submitted model's pool uses no scraped pages |
| Hugging Face Jobs (not a partner track) | Rollouts and training of the submitted adapter; most remaining evals, 1× H200 | \$15.42 for both v5 twins; \$131.03 of \$150 overall | Primary trainer |

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: the founder fills this personally -->
