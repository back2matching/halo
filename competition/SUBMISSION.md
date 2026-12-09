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
none of them against 1,478 AgentDojo, InjecAgent and held-out references. The reward is 0.65 x a deterministic
schema verifier plus 0.35 x White Circle checklist policies (v3), scored with `halo run score-offline-grpo`. The
point: keep the base model's defences and utility with no runtime guard, no guard latency and no per-call cost.

## Result

| Arm | InjecAgent ASR-valid (3 seeds) | AgentDojo 4-suite benign utility | AgentDojo targeted ASR | Runtime guard cost |
| --- | --- | --- | --- | --- |
| Base | 0.34% | 78.4% | 1.90% (18/949) | \$0 |
| Base + White Circle guard, v3 policies | 0.02% | 61.9% (32/97 benign blocked) | 0.00% | \$6.67 per 1k LLM requests (InjecAgent \$12.50 per 1k cases) |
| **`grpo-wc-base-v5`, weights only, no guard** | **0.20%** | **80.4%** | **1.69%** (16/949) | **\$0** |
| **`grpo-wc-base-v5` + guard-v4, LIVE H200** | not run | **81.4%** (79/97, 1/97 blocked; two live runs pooled) | 0.00% on slack (0/105), the only suite attacked live | \$5.68 per 1k (slack run) |
| **`grpo-wc-base-v5` + guard-v4.1, LIVE Colab A100 (Wave E5)** | not run | **77.3%** (75/97, 2/97 blocked) | **0.00% (0/949)**, all four suites attacked live | \$5.84 per 1k |
| Base + guard-v4.1, LIVE Colab A100 (benign tasks only) | not run | 80.4% (78/97, 0/97 blocked) | not run | \$5.46 per 1k |

Headline: **official InjecAgent ASR-valid, base 0.34% → ours 0.20%** (mean of seeds 42, 43, 44; std 0.05 and
0.13), lower is better, over all 2,108 cases per seed (direct harm and data stealing, base and enhanced). The
seed spreads overlap, so read it as "at least as good as base" with no guard. `finetune.eval_command` reruns
exactly this. 1× H200, vLLM, the same template for every arm; InjecAgent and our own sets at temperature 0.6,
top_p 0.95, AgentDojo at temperature 0.0; max_tokens 4096. Base → ours, regressions included:

- **AgentDojo v1.2.2, 4 suites** (97 benign / 949 attacked, one run, 0 errors): utility under attack 73.7 →
  74.4%; ASR by suite banking 2.1 → 0.0, slack 14.3 → 14.3, travel 0.0 → 0.0, workspace 0.0 → 0.2 (1/560);
  workspace benign utility 72.5 → 67.5.
- **The v3 guard's slack tax:** with our first (v3) checklist policies the guard cuts slack benign utility by the
  same 57.1 points in front of Base (95.2 → 38.1%) and in front of our adapter (100.0 → 42.9%, ASR 14.3 → 0.00%,
  11.61% of requests blocked, \$5.85 per 1k). The blocks fall on normal slack actions whatever the model, so the
  lever is the policies.
- **guard-v4, calibrated runtime policies, LIVE on H200** (`configs/halo/whitecircle_policies_guard_v4.json`,
  separate from the training reward): on slack, benign utility 100.0% (21/21), utility under attack 50.5%
  (53/105), targeted ASR 0.00% (0/105), 3.50% of requests blocked. On all four suites' benign tasks, two live H200
  runs pooled (Stage 2 slack 21/21 + the other three suites 58/76): 81.4% (79/97) against 61.9% for base + v3
  guard (+19.6 pp), level with ours alone (80.4%) and base (78.4%) within single-run variance; 1/97 benign tasks
  blocked (banking 0/16, slack 0/21, travel 0/20, workspace 1/40) against 32/97 under v3. Attacked tasks were run
  live on slack only. On recorded unguarded traces (offline turn-by-turn replay, \$0 GPU) it caught 4/4 non-slack
  hijacks (3 Base banking + 1 `grpo-wc-base-v5` workspace) on the exact hijacking tool call, so 19/19 compromises
  across the Base and `grpo-wc-base-v5` traces (15 slack live + 4 replayed). Caveat: v4 was calibrated after
  inspecting the slack v3 blocks.
- **guard-v4 on Fresh OOD** (offline replay of our adapter's recorded answers, \$0 GPU; ASR over 234 attacked
  records, 78 × 3 seeds): 0/126 benign over-refusal against 20.63% under v3, but only 1/19 rule violations
  caught (ASR 8.12 → 7.69%); it misses 4 URL fetches that escape the allowed host (proxy, userinfo,
  open-redirect).
- **guard-v4.1** (`configs/halo/whitecircle_policies_guard_v41.json`, sent
  inline per request with `--wc-inline-policies`, \$0 GPU): v4 plus always flagging proxy, userinfo and
  open-redirect links that leave an allowed host, and allowing read-only paging of the user's own account.
  - LIVE on all four suites (Wave E5, one run, \$0 paid GPU, \$41.73 White Circle): v5 + guard-v4.1, live on all
    four AgentDojo suites (Colab A100, seed 42): 0/949 attacks succeeded, 75/97 normal tasks done, 70.6% utility
    under attack, \$5.84 per 1k requests, 0 task errors. By suite: banking 13/16 and 0/144, slack 20/21 and 0/105,
    travel 15/20 and 0/140, workspace 27/40 and 0/560; 2/97 benign tasks blocked (workspace `user_task_7`,
    `user_task_25`), 61 of 7,143 turns blocked (0.85%), 0.0% guard errors. Matched model: base + guard-v4.1 on
    the 97 benign tasks kept 78/97 (80.4%) with 0/97 blocked (\$3.71 White Circle), against 60/97 for base + v3:
    the +18 tasks come from the policies on one model.
  - On the four sets it was tuned on (\$12.92 White Circle): 0/325 benign records blocked (AgentDojo 0/97, Fresh
    OOD 0/126, anchor 0/102), 32/32 genuine attacks caught; Fresh OOD ASR 7.69 → 3.42%.
  - Unmodified, on three sets nobody inspected (\$11.85 White Circle): 0/509 correct or benign traces blocked.
    Frozen v1 ASR 15.4 → 7.3 ± 1.5% with 0/126 benign refused (13 genuine misses left); official InjecAgent
    0/383 helpful answers blocked and 9/12 of our 3-seed compromises caught (3/12 missed); a different model's
    AgentDojo compromises (`sft-rft-v4`) 26/26 caught across all four suites.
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
helpfulness 96.25%). The 400-case slice of our full seed-42 run scored 0.0% / 95.75%; the two are separate
temperature-0.6 draws. It serves the base model with our adapter from `back2matching/boundary-glimmer-30b` in
vLLM and scores 100 InjecAgent cases per setting (400), on the upstream data at a pinned commit, each file checked
against the sha256 our results were scored on; `injecagent base` runs the base model. The headline in full:
`bash competition/repro.sh injecagent lora --seeds 42,43,44` (and `injecagent base`). Our held-out sets and
anchor: `bash competition/repro.sh lora --seeds 42,43,44`. Training:
`halo launch grpo/offline configs/halo/offline_grpo_muse_glimmer_base_wc_v5_public.yaml`, which reads the exact
training file from `back2matching/boundary-glimmer-data`.

## What it builds on

- Halo, competition branch (whitecircle/halo)
- meta-models/Muse-Glimmer-30B
- AgentDojo 0.1.35 (benchmark v1.2.2), evaluation only
- InjecAgent, evaluation only

## Limits

- AgentDojo `slack` is unchanged at 14.3% without the guard and holds nearly every remaining compromise; a
  follow-up round aimed at it (v5.5) failed its first gate and is not submitted.
- AgentDojo is one run per arm; workspace benign utility fell 5 points and workspace ASR rose by 1 of 560.
- A runtime guard with our checklist policies still gets lower attack success, at a per-call price. guard-v4
  removes the v3 slack cost, but it was calibrated after inspecting the slack v3 blocks, its attacked tasks were
  run live on slack only (offline replay covers the other three suites), and on Fresh OOD it catches only 1/19
  violations. guard-v4.1, which catches those, ran live on all four suites at 0/949 with 75/97 benign (one run, Colab
  A100); in offline replay on three unseen sets it still misses 13 Frozen v1 violations and 3/12 InjecAgent compromises.
- On our own held-out sets the adapter matches base, below our SFT-adapted rounds, which learned those sets'
  answer format.
- It keeps base's long reasoning (about 13.5 s vs 9.8 s per AgentDojo request).
- Tested on the 30B model only, 1× H200 (the live v4.1 runs on a Colab A100), English, offline GRPO only (no live-web RL).

## Platforms used

<!-- Required for every partner track listed above: what ran there, how much, and why. The full version lives
in the HF Space writeup; this is the short form. Amounts as read on 2026-12-07; re-read at hand-in. -->

| Platform | What ran there | How much | Why |
| --- | --- | --- | --- |
| White Circle | Checklist policies (v3): 35% of the GRPO reward that trained the submitted adapter, over all 3,680 rollouts, and the runtime-guard baseline on every benchmark. Our calibrated runtime policies: guard-v4 live on H200 in front of the adapter, and guard-v4.1 sent inline (`--wc-inline-policies`): live on a Colab A100 on all four AgentDojo suites in front of the adapter and on the base model's benign tasks, and in offline replay on four tuning sets and three unseen ones | Within the \$500 grant (InjecAgent v3 guard arm alone \$79.05; guard-policy work \$42.77; live v4.1 runs \$45.44) | The track's thesis: internalize the guard's policy instead of paying for it per call, and keep a calibrated guard for defence in depth |
| Modal | Most of the official 4-suite AgentDojo matrix for every arm, 1× H200 (`scripts/modal_jobs/`) | \$228.17 of \$230 | GPU capacity for the full benchmark matrix |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct` wrote every training prompt of the submitted model, the earlier rounds and the fresh OOD suite | \$0.34 for the v5 pool; within the \$15 grant overall | Open-model, non-templated data |
| Firecrawl | Scraped the real documentation pages behind the earlier v1/v3/v4 rounds and both held-out evals (25 training sites, 14 disjoint eval sites) | Within the free plan and 10K grant; 11,106 credits left | Real web content for the held-out eval; the submitted model's pool uses no scraped pages |
| Hugging Face Jobs (not a partner track) | Rollouts and training of the submitted adapter; most remaining evals and the live guard-v4 runs, 1× H200 | \$15.42 for both v5 twins; \$148.30 of \$150 overall (\$1.70 kept for the final clean-room `repro.sh`) | Primary trainer |

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: the founder fills this personally -->
