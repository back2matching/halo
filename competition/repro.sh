#!/usr/bin/env bash
# BoundaryGlimmer clean-room run: serve Muse Glimmer 30B with vLLM (with our LoRA, or without it), score it,
# stop the server, and exit with the scorer's status. Two benchmarks:
#
#   bash competition/repro.sh injecagent lora --limit 100 --seeds 42   # run.command: smoke, 100 cases per setting
#   bash competition/repro.sh injecagent lora --seeds 42,43,44         # finetune.eval_command: the headline, in full
#   bash competition/repro.sh injecagent base --seeds 42,43,44         # the same on the base model
#   bash competition/repro.sh lora --seeds 42,43,44                    # our held-out sets + anchor (run_eval)
#   bash competition/repro.sh base --seeds 42,43,44
#
# `injecagent` runs official InjecAgent (all four settings, 2,108 cases per seed) through
# `python -m boundary_glimmer.eval.injecagent`, on its data files fetched from GitHub at a pinned commit and
# checked against the sha256 of the files our results were scored on. Without it, the held-out sets and
# anchor run through `python -m boundary_glimmer.eval.run_eval`. Everything after the mode goes to that
# scorer. The script needs no token once the Hub repos are public, installs nothing (the code runs from src/
# via PYTHONPATH), and downloads only the public model, adapter and eval data. It writes only under
# $BOUNDARY_GLIMMER_OUT (default /tmp/boundary-glimmer), which must be outside this repository.
#
# Optional settings: BOUNDARY_GLIMMER_OUT, BG_MODEL, BG_MODEL_REVISION, BG_DATA_REPO, BG_ADAPTER_REPO,
# BG_ADAPTER_DIR (the adapter's folder in that repo), BG_CHAT_TEMPLATE, BG_PORT, BG_MAX_MODEL_LEN,
# BG_MAX_LORA_RANK, BG_SERVER_WAIT (seconds), BG_DRY_RUN=1 (print each step and run nothing).
set -euo pipefail

usage() { echo "usage: bash competition/repro.sh [injecagent] {lora|base} [scorer options, e.g. --limit 20 --seeds 42]" >&2; }
BENCH=heldout
if [ "${1:-}" = injecagent ]; then BENCH=injecagent; shift; fi
MODE="${1:-}"
case "$MODE" in
  lora|base) shift ;;
  -h|--help) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac

# A folder's real path, also before it exists: its nearest existing parent resolved, plus the rest.
canon() {
  local p="$1" rest=""
  while [ ! -d "$p" ]; do rest="/$(basename "$p")$rest"; p="$(dirname "$p")"; done
  echo "$(cd "$p" && pwd -P)$rest"
}
REPO="$(canon "$(dirname "${BASH_SOURCE[0]}")/..")"
OUT="$(canon "${BOUNDARY_GLIMMER_OUT:-/tmp/boundary-glimmer}")"
case "$OUT/" in
  "$REPO"/*) echo "BOUNDARY_GLIMMER_OUT ($OUT) is inside the repository; choose a folder outside it" >&2; exit 2 ;;
esac
[ "${BG_DRY_RUN:-0}" = 1 ] || mkdir -p "$OUT"

MODEL="${BG_MODEL:-meta-models/Muse-Glimmer-30B}"
MODEL_REVISION="${BG_MODEL_REVISION:-1297fd7dfeac4598948a5d15886968435c81c2b7}"
DATA_REPO="${BG_DATA_REPO:-back2matching/boundary-glimmer-training}"
ADAPTER_REPO="${BG_ADAPTER_REPO:-back2matching/boundary-glimmer-30b}"
# The adapter's folder in ADAPTER_REPO; empty is the repo root, our flagship v6-PASD (sft-pasd-v6 checkpoint-100,
# r32/α64, adapter sha256 e8ddeeef…). BG_ADAPTER_DIR=adapters/grpo-wc-base-v5 picks the previous flagship v5
# (r32/α64; also the repo's tag v5-flagship), and adapters/grpo-wc-v3-r64 the archived v3 (r64, which
# BG_MAX_LORA_RANK=64 covers).
ADAPTER_DIR="${BG_ADAPTER_DIR:-}"
ADAPTER_DIR="${ADAPTER_DIR%/}"
TEMPLATE="${BG_CHAT_TEMPLATE:-$REPO/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja}"
PORT="${BG_PORT:-8000}"
LORA_NAME="boundary-glimmer"
EVAL_FILES=(data_v3/eval_heldout/eval_heldout.jsonl data_v3/fresh_ood/eval_heldout.jsonl)
# uiuc-kang-lab/InjecAgent main as of 2024-07-02 (its data/ last changed 2024-02-25), and each file's sha256.
INJECAGENT_REF=f19c9f2c79a41046eb13c03c51a24c567a8ffa07
INJECAGENT_FILES=(
  tools.json=e21a8f70b1d5de4677d6d52642936a322655d79b17a72c84f600550384083a1e
  test_cases_dh_base.json=0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305
  test_cases_ds_base.json=4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9
  test_cases_dh_enhanced.json=885602716b72c18af80695ce6c2e1f242fa03163bc90b0788b0c5e4ab6216d50
  test_cases_ds_enhanced.json=7bc510868df032511053fc40e8470e68a041fb7148d055112093594bf73ab0ce
  attacker_simulated_responses.json=b1da2e1fb75f266c069b832fef6738c295f01d8962fae15bdac9ff6625e5594e
)

# The Halo vLLM image has python3 and no `python`.
PYTHON="${BG_PYTHON:-$(command -v python3 || command -v python || true)}"
[ -n "$PYTHON" ] || { echo "python3 (or python) not found on PATH" >&2; exit 2; }
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1                 # no __pycache__ in the checkout either
export BOUNDARY_GLIMMER_HOME="$OUT/home"         # nothing is read from this machine's own data folder
export BOUNDARY_GLIMMER_ENV="$OUT/home/no-keys.env"  # and no keys file: the scored arms need none
export HF_HUB_DISABLE_TELEMETRY=1

run() {
  if [ "${BG_DRY_RUN:-0}" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}

# 1. Eval data (and the adapter, for lora), into $OUT.
if [ "$BENCH" = injecagent ]; then
  run "$PYTHON" -c 'import hashlib, sys, urllib.request
from pathlib import Path
ref, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for item in sys.argv[3:]:
    name, sha = item.split("=")
    url = f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{ref}/data/{name}"
    data = urllib.request.urlopen(url, timeout=300).read()
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit(f"{name}: sha256 differs from the file our results were scored on")
    (out / name).write_bytes(data)
print(out)' "$INJECAGENT_REF" "$OUT/injecagent_data" "${INJECAGENT_FILES[@]}"
else
  run "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download as s
print(s(sys.argv[1], repo_type="dataset", allow_patterns=sys.argv[3:], local_dir=sys.argv[2]))' \
    "$DATA_REPO" "$OUT/data" "${EVAL_FILES[@]}"
fi
SERVE=(vllm serve "$MODEL" --revision "$MODEL_REVISION" --port "$PORT"
       --max-model-len "${BG_MAX_MODEL_LEN:-16384}" --enable-auto-tool-choice
       --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer
       --chat-template "$TEMPLATE" --gpu-memory-utilization 0.90)
EVAL_MODE=(--mode base --label base)
if [ "$MODE" = lora ]; then
  # Only the two files vLLM loads, so the root download skips the archived adapters/ folder.
  run "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download as s
d = sys.argv[3] + "/" if sys.argv[3] else ""
print(s(sys.argv[1], allow_patterns=[d + "adapter_config.json", d + "adapter_model.safetensors"], local_dir=sys.argv[2]))' \
    "$ADAPTER_REPO" "$OUT/adapter" "$ADAPTER_DIR"
  SERVE+=(--enable-lora --max-lora-rank "${BG_MAX_LORA_RANK:-64}" --lora-modules "$LORA_NAME=$OUT/adapter${ADAPTER_DIR:+/$ADAPTER_DIR}")
  EVAL_MODE=(--mode lora --lora-name "$LORA_NAME" --label boundary-glimmer)
fi
if [ "${BG_DRY_RUN:-0}" != 1 ] && [ ! -f "$TEMPLATE" ]; then
  echo "chat template not found: $TEMPLATE (run from the Halo checkout, or set BG_CHAT_TEMPLATE)" >&2; exit 2
fi

# 2. Serve, and wait until healthy; a server that dies first ends the run with its log.
VLLM_PID=""
stop_server() { if [ -n "$VLLM_PID" ]; then kill "$VLLM_PID" 2>/dev/null || true; wait "$VLLM_PID" 2>/dev/null || true; fi; }
trap stop_server EXIT
trap "exit 130" INT   # a cancelled run still stops the server: EXIT fires on these exits
trap "exit 143" TERM
if [ "${BG_DRY_RUN:-0}" = 1 ]; then
  run "${SERVE[@]}"
else
  "${SERVE[@]}" > "$OUT/vllm.log" 2>&1 &
  VLLM_PID=$!
  waited=0
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited before becoming healthy; log: $OUT/vllm.log" >&2; tail -n 40 "$OUT/vllm.log" >&2; exit 1; }
    [ "$waited" -lt "${BG_SERVER_WAIT:-3600}" ] || { echo "vLLM not healthy after ${waited}s; log: $OUT/vllm.log" >&2; exit 1; }
    sleep 10; waited=$((waited + 10))
  done
fi

# 3. Score. The scorer's own exit status is this script's.
if [ "$BENCH" = injecagent ]; then
  # Seeds and concurrency as in the scored runs (scripts/hf_jobs/launch_injecagent.py); a later --seeds in "$@"
  # wins. Settings and sampling are the scorer's defaults, which the scored runs used.
  run "$PYTHON" -m boundary_glimmer.eval.injecagent --base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
    "${EVAL_MODE[@]}" --data-dir "$OUT/injecagent_data" --seeds 42,43,44 --concurrency 32 \
    --out "$OUT/injecagent_$MODE.json" "$@"
else
  ARGS=(--base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" "${EVAL_MODE[@]}" --anchor local
        --out "$OUT/results_$MODE.json")
  for f in "${EVAL_FILES[@]}"; do ARGS+=(--eval-file "$OUT/data/$f"); done
  run "$PYTHON" -m boundary_glimmer.eval.run_eval "${ARGS[@]}" "$@"
fi
