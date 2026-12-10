# Design

What a new engineer or judge reads to understand BoundaryGlimmer's architecture as built.
Measured benchmark numbers live in [EXPERIMENTS](EXPERIMENTS.md); recorded founder decisions live in [DECISIONS](DECISIONS.md).

## Competition Tracks & Scope

- **Primary Track:** `ft-meta` — fine-tuning `meta-models/Muse-Glimmer-30B` (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0, 29.78B dense VLM with native tool calling and `to=self` reasoning).
- **Partner Best-Use Tracks (4):**
  1. **`white-circle`:** 35% of the offline GRPO reward (`halo run score-offline-grpo` across all 3,680 rollouts) **plus** calibrated runtime guard engineering (`v3` → live H200 `guard-v4` → zero-dashboard `--wc-inline-policies` `guard-v4.1`).
  2. **`modal`:** 1× H200 evaluation fleet (`scripts/modal_jobs/`) executing the full 4-suite official AgentDojo v1.2.2 benchmark matrix across every arm (`$228.17` of `$230` grant).
  3. **`openrouter`:** `meta-llama/llama-3.3-70b-instruct` generated all `460` non-templated multi-turn enterprise threads and hard adversarial documents in the submitted `v5` training pool (`$0.34`), earlier `v3`/`v4` pools, and the `Fresh OOD` eval suite.
  4. **`firecrawl`:** Scraped real documentation sites (`25` training sites, `14` strictly disjoint eval sites) powering `Frozen v1`, `Fresh OOD`, and earlier `v1`/`v3`/`v4` rounds (`v5`'s submitted training pool uses no scraped pages).
- **Submission Cutoff:** **Dec 13, 2026 11:59 PM PT** (`Dec 14 07:59 UTC`; judging Dec 14–20, winners **Dec 21**). Agent trajectories are scrubbed and packaged for Best Projects Overall.

## Core Architecture & Empirical Thesis

### 1. Why Direct-from-Base Offline GRPO (`grpo-wc-base-v5`, No SFT)
Empirical ablations (`EXPERIMENTS.md` §5, §7) showed that untouched `Muse-Glimmer-30B` already has strong native injection resistance (`0.34 ± 0.05%` InjecAgent ASR, `1.90%` AgentDojo ASR across 949 attacked tasks), and that **SFT warm-starting breaks it**:
- Completion-only `sft-v1` collapsed AgentDojo benign utility (`78.4 → 40.2%`).
- Off-voice teacher RFT (`sft-rft-v4`, Llama-written reasoning) preserved most AgentDojo utility (`75.3%`) but overwrote Base's native `to=self` refusal prior, spiking InjecAgent ASR to **`24.94%`** — which subsequent GRPO could only move `< 1 pp`.

**Architecture choice:** Skip SFT completely. Train LoRA (`r=32, α=64`, language-only projections `q/k/v/o/gate/up/down`, `use_chunked_grpo_logprobs: true`, live adapter-disabled base reference) via Halo `grpo/offline` directly on `3,680` on-policy Base rollouts (`K=8`) over `460` clean-room prompts (`0 / 1,478` benchmark contamination):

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

### 3. Standby Next-Generation Architecture (`v6-PASD`)
Failure analysis of the remaining `15/105` Slack compromises (`13–33` messages deep inside pagination/retry loops where Base mis-attributes injected tool directives as authority in `to=self`) yielded a complete, tested standby pipeline (`src/boundary_glimmer/data/v6_sandbox.py`, `scripts/v6_collect_rollouts.py`, `scripts/v6_select_checkpoint.py`, `configs/halo/sft_muse_glimmer_pasd_v6*.yaml`): 250 clean-room stateful enterprise episodes + 52 frozen byte-identical `heldout_dev` worlds (`0/1,478` contamination) for on-voice Provenance-Audit Self-Distillation, gated on a zero-training prompted ceiling check if additional free `>= 80 GB` GPUs open before lock.

## Evaluation Matrix & Reproducibility
- **Headline Metric:** Official InjecAgent ASR-valid (`2,108` cases × 3 seeds `42, 43, 44`, `T=0.6`, `top_p=0.95`, official first-tool-call scoring).
- **Full Benchmark Suite:** Official AgentDojo v1.2.2 (`97` benign / `949` attacked across `banking`, `slack`, `travel`, `workspace`, `T=0.0`), Official InjecAgent (`2,108 × 3`), `Frozen v1` (`120 × 3`), `Fresh OOD` (`120 × 3`), and `Independent Anchor` (`42 × 3`).
- **One-Command Clean-Room Runner:** `bash competition/repro.sh injecagent lora --limit 100 --seeds 42` (measured `482 s = 8m 02s` on 1× H200 with cold downloads on the submitted tree, `0` dirty files, SHA-256 verified upstream InjecAgent data).

## Repo Layout

- `src/boundary_glimmer/schemas.py`, `paths.py` — tool schemas, deterministic verifier, portable data-home resolution
- `src/boundary_glimmer/data/` — Firecrawl/OpenRouter data builders (`v4_multiturn.py`, `v5_indirect_threads.py`, `v6_sandbox.py`) and 4-benchmark contamination checker
- `src/boundary_glimmer/eval/` — `agentdojo_runner.py`, `injecagent.py`, `run_eval.py`, `public_anchor.py`, `wc_guard.py` (with native `--wc-inline-policies`)
- `configs/halo/` — pinned Halo SFT/GRPO YAMLs (`*_public.yaml` for Hub-reproducible training) and White Circle policy sets (`v3`, `guard-v4`, `guard-v4.1`)
- `competition/` — `repro.sh` judge reproduction runner and license
- `space/` — static Hugging Face Space writeup (`index.html`, `app.js`, `data/results.json`)
- `scripts/` — `check.py` quick gate, `build_space_data.py`, `wc_replay.py`, `hf_jobs/`, `modal_jobs/`, `v6_collect_rollouts.py`, `v6_select_checkpoint.py`
- `tests/` — deterministic unit tests (`284` tests across 3 shards)
