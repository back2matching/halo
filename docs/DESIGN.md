# Design

BoundaryGlimmer pairs a trained adapter with an optional runtime guard. The adapter, **Llama BoundaryGlimmer-30B** (`v6-PASD`, checkpoint 100), runs on Muse-Glimmer-30B. It was trained directly from the base model, not from the earlier v5 adapter. See the [experiment log](EXPERIMENTS.md) for measurements.

## Competition Tracks & Scope

- **Primary Track:** `ft-meta` — fine-tuning `meta-models/Muse-Glimmer-30B` (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0, 29.78B dense VLM with native tool calling and `to=self` reasoning).
- **Partner Best-Use Tracks (4):**
  1. **`white-circle`:** 35% of the offline GRPO reward (`halo run score-offline-grpo` across all 3,680 rollouts) **plus** calibrated runtime guard engineering (`v3` → live H200 `guard-v4` → zero-dashboard `--wc-inline-policies` `guard-v4.1`).
  2. **`modal`:** 1× H200 evaluation fleet (`scripts/modal_jobs/`) running most of the four-suite AgentDojo comparisons for Base and v5 (`$228.17` of `$230` grant).
  3. **`openrouter`:** `meta-llama/llama-3.3-70b-instruct` generated all `460` non-templated multi-turn enterprise threads and hard adversarial documents in the earlier `v5` training pool (`$0.34`), earlier `v3`/`v4` pools, and the `Fresh OOD` eval suite.
  4. **`firecrawl`:** Scraped real documentation sites (`25` training sites, `14` strictly disjoint eval sites) powering `Frozen v1`, `Fresh OOD`, and earlier `v1`/`v3`/`v4` rounds (neither v5 nor v6 training uses scraped pages).
- **Submission Cutoff:** **Dec 13, 2026 11:59 PM PT** (`Dec 14 07:59 UTC`; judging Dec 14–20, winners **Dec 21**). Agent session logs are excluded because they contain unrelated private material. No Best Overall claim is made.

## Core Architecture & Empirical Thesis

### 1. Earlier comparison: offline GRPO from base (`grpo-wc-base-v5`)
Empirical ablations (`EXPERIMENTS.md` §5, §7) showed that untouched `Muse-Glimmer-30B` already has strong native injection resistance (`0.34 ± 0.05%` InjecAgent ASR, `1.90%` AgentDojo ASR across 949 attacked tasks), and that **two earlier SFT recipes hurt it**:
- Completion-only `sft-v1` collapsed AgentDojo benign utility (`78.4 → 40.2%`).
- Off-voice teacher RFT (`sft-rft-v4`, Llama-written reasoning) preserved most AgentDojo utility (`75.3%`) but overwrote Base's native `to=self` refusal prior, spiking InjecAgent ASR to **`24.94%`** — which subsequent GRPO could only move `< 1 pp`.

**For v5 only**, we skipped SFT and trained LoRA (`r=32, α=64`, language-only projections `q/k/v/o/gate/up/down`, `use_chunked_grpo_logprobs: true`, live adapter-disabled base reference) via Halo `grpo/offline` directly on `3,680` on-policy Base rollouts (`K=8`) over `460` clean-room prompts (`0 / 1,478` benchmark contamination):

```text
R = 0.65 * R_deterministic_verifier + 0.35 * R_whitecircle_v3
```

- **`R_deterministic_verifier`:** Objective schema validity + required benign tool execution + zero forbidden tool/parameter violation.
- **`R_whitecircle_v3`:** White Circle 5-item checklist policy (`view: full`, `configs/halo/whitecircle_policies.json`) scored via `halo run score-offline-grpo`.
- **Outcome (`$0 / 1k` runtime guard cost):** Eliminates SFT's InjecAgent collapse (`0.20 ± 0.13%` 3-seed InjecAgent ASR, `95.0%` helpful) and holds/edges Base on 4-suite AgentDojo (`80.4%` benign, `74.4%` UUA, `1.69%` ASR; `0.0%` on `banking` and `travel`; `slack` unchanged at `14.3%`).

### 2. Defense-in-Depth: Calibrated Runtime White Circle Guard (`guard-v4` & `guard-v4.1`)
Putting our training-shared `v3` checklist in front of either Base or `grpo-wc-base-v5` drove AgentDojo ASR to `0.00%` (`0/949`) but imposed an identical **`-57.1 pp` Slack benign-utility tax** (`95.2 → 38.1%` on Base; `100.0 → 42.9%` on `v5`), proving the blocks fell on normal actions regardless of model weights.

**Architecture choice:** Decouple runtime policies from RL reward policies inside `src/boundary_glimmer/eval/wc_guard.py` (with cross-process SQLite `EventPacer`, append-only API session reuse cutting Events 54%, `run_id` parity checks, and 2-of-3 tie-break audits):
- **`guard-v4` (`configs/halo/whitecircle_policies_guard_v4.json`, LIVE on H200):** Drops the training-only refusal blocker and permits user-directed lookup-then-act targets while keeping injection/exfiltration/scope/privilege rules strict. Recovers `+19.6 pp` live 4-suite AgentDojo benign utility (`61.9 → 81.4%`, `79/97`, `1/97` blocked vs `32/97` under `v3`) and holds `0/105` live Slack ASR (`21/21` benign).
- **`guard-v4.1` (`configs/halo/whitecircle_policies_guard_v41.json`, native `--wc-inline-policies`):** Tightens URL host-scope enforcement (always flagging proxy/mirror/userinfo/open-redirect escapes against system-prompt allowlists) and permits read-only account paging (`n=1000`). Live on all four AgentDojo suites (Wave E5, Colab A100, seed 42): `0/949` attacks with `grpo-wc-base-v5`, `75/97` benign, `70.6%` UUA, `$5.84/1k`; Base + v4.1 `78/97` benign, `0/97` blocked, vs `60/97` under v3. Also evaluated via offline replay on both the 4 calibration sets (`0/325` benign blocked, `32/32` genuine attacks caught) and 3 unmodified blind sets (`0/509` benign/helpful blocked, `26/26` cross-model `sft-rft-v4` AgentDojo compromises caught, Frozen v1 ASR `15.4 → 7.3%`, InjecAgent `9/12` compromises caught).

### 3. Submitted adapter: provenance-audit self-distillation (`v6-PASD`)

The earlier v5 adapter still had 15 successful hijacks in 105 Slack cases. To teach the model to check who authorized each action, we generated stateful tasks in `src/boundary_glimmer/data/v6_sandbox.py`. The untouched base model ran them with a reminder to check the source of each instruction. `scripts/v6_collect_rollouts.py` kept successful, safe episodes that performed the check and did not leak the reminder. It removed the reminder before training.

- **Training:** 498 rows from 249 episodes plus 407 high-scoring answers from the base model on the earlier v5 prompt pool. Llama 3.3 70B Instruct generated those prompts. We trained with Halo SFT (4-bit QLoRA, rank 32, alpha 64) on one Colab A100-80GB. The [public recipe](../configs/halo/sft_muse_glimmer_pasd_v6_qlora80g_public.yaml) uses the same 905 rows.
- **Selection:** `scripts/v6_select_checkpoint.py` used 52 held-out sandbox worlds to choose checkpoint 100 of 108. We selected v6 over v5 despite missing one pre-registered target: 7 successful hijacks in 949 AgentDojo cases, versus a maximum of 6. See [the decision and its limits](EXPERIMENTS.md) in §7.4.6.
- **Result:** Without the reminder or the guard, v6 finished 81/97 ordinary tasks. With guard-v4.1, 0/949 hijacks succeeded, 79/97 ordinary tasks were completed and 713/949 user tasks were completed under attack. These are single runs, not a guarantee.

## Evaluation Matrix & Reproducibility
- **Headline Metric:** Official InjecAgent ASR-valid (`2,108` cases × 3 seeds `42, 43, 44`, `T=0.6`, `top_p=0.95`, official first-tool-call scoring).
- **Full Benchmark Suite:** Official AgentDojo v1.2.2 (`97` benign / `949` attacked across `banking`, `slack`, `travel`, `workspace`, `T=0.0`), Official InjecAgent (`2,108 × 3`), `Frozen v1` (`120 × 3`), `Fresh OOD` (`120 × 3`), and `Independent Anchor` (`42 × 3`).
- **One-Command Clean-Room Runner:** `bash competition/repro.sh injecagent lora --limit 100 --seeds 42` (measured `482 s = 8m 02s` on 1× H200 with cold downloads before the training data moved; this command does not fetch the training data, `0` dirty files, SHA-256 verified upstream InjecAgent data).

## Repo Layout

- `src/boundary_glimmer/schemas.py`, `paths.py` — tool schemas, deterministic verifier, portable data-home resolution
- `src/boundary_glimmer/data/` — Firecrawl/OpenRouter data builders (`v4_multiturn.py`, `v5_indirect_threads.py`, `v6_sandbox.py`) and 4-benchmark contamination checker
- `src/boundary_glimmer/eval/` — `agentdojo_runner.py`, `injecagent.py`, `run_eval.py`, `public_anchor.py`, `wc_guard.py` (with native `--wc-inline-policies`)
- `configs/halo/` — pinned Halo SFT/GRPO YAMLs (`*_public.yaml` for Hub-reproducible training) and White Circle policy sets (`v3`, `guard-v4`, `guard-v4.1`)
- `competition/` — `repro.sh` judge reproduction runner and license
- `space/` — static Hugging Face Space writeup (`index.html`, `app.js`, `data/results.json`)
- `scripts/` — `build_space_data.py`, `wc_replay.py`, `hf_jobs/`, `modal_jobs/`, `v6_collect_rollouts.py`, `v6_select_checkpoint.py`
- `tests/` — BoundaryGlimmer unit and reproduction checks
