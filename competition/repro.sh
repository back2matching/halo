#!/usr/bin/env bash
# BoundaryGlimmer clean-room run: serve Muse Glimmer 30B with vLLM (with our LoRA, or without it), score it on
# our two held-out sets plus the public anchor, stop the server, and exit with the scorer's status.
#
#   bash competition/repro.sh lora --limit 20 --seeds 42     # run.command: a few-minute smoke run
#   bash competition/repro.sh lora --seeds 42,43,44          # finetune.eval_command on our model
#   bash competition/repro.sh base --seeds 42,43,44          # the same command on the base model
#
# Everything after the mode goes to `python -m boundary_glimmer.eval.run_eval`. It needs no token once the
# Hub repos are public, installs nothing (the code runs from src/ via PYTHONPATH), and downloads only the
# public model, adapter and eval data. It writes only under $BOUNDARY_GLIMMER_OUT (default
# /tmp/boundary-glimmer), which must be outside this repository.
#
# Optional settings: BOUNDARY_GLIMMER_OUT, BG_MODEL, BG_MODEL_REVISION, BG_DATA_REPO, BG_ADAPTER_REPO,
# BG_ADAPTER_DIR (the adapter's folder in that repo), BG_CHAT_TEMPLATE, BG_PORT, BG_MAX_MODEL_LEN,
# BG_MAX_LORA_RANK, BG_SERVER_WAIT (seconds), BG_DRY_RUN=1 (print each step and run nothing).
set -euo pipefail

usage() { echo "usage: bash competition/repro.sh {lora|base} [run_eval options, e.g. --limit 20 --seeds 42]" >&2; }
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
DATA_REPO="${BG_DATA_REPO:-back2matching/boundary-glimmer-data}"
ADAPTER_REPO="${BG_ADAPTER_REPO:-back2matching/boundary-glimmer-30b}"
ADAPTER_DIR="${BG_ADAPTER_DIR:-adapters/grpo-wc-v3-r64}"
TEMPLATE="${BG_CHAT_TEMPLATE:-$REPO/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja}"
PORT="${BG_PORT:-8000}"
LORA_NAME="boundary-glimmer"
EVAL_FILES=(data_v3/eval_heldout/eval_heldout.jsonl data_v3/fresh_ood/eval_heldout.jsonl)

# The Halo vLLM image has python3 and no `python`.
PYTHON="${BG_PYTHON:-$(command -v python3 || command -v python || true)}"
[ -n "$PYTHON" ] || { echo "python3 (or python) not found on PATH" >&2; exit 2; }
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export BOUNDARY_GLIMMER_HOME="$OUT/home"         # nothing is read from this machine's own data folder
export BOUNDARY_GLIMMER_ENV="$OUT/home/no-keys.env"  # and no keys file: the scored arms need none
export HF_HUB_DISABLE_TELEMETRY=1

run() {
  if [ "${BG_DRY_RUN:-0}" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}

# 1. Eval data (and the adapter, for lora) from the Hub, into $OUT.
run "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download as s
print(s(sys.argv[1], repo_type="dataset", allow_patterns=sys.argv[3:], local_dir=sys.argv[2]))' \
  "$DATA_REPO" "$OUT/data" "${EVAL_FILES[@]}"
SERVE=(vllm serve "$MODEL" --revision "$MODEL_REVISION" --port "$PORT"
       --max-model-len "${BG_MAX_MODEL_LEN:-16384}" --enable-auto-tool-choice
       --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer
       --chat-template "$TEMPLATE" --gpu-memory-utilization 0.90)
EVAL_MODE=(--mode base --label base)
if [ "$MODE" = lora ]; then
  run "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download as s
print(s(sys.argv[1], allow_patterns=[sys.argv[3] + "/*"], local_dir=sys.argv[2]))' \
    "$ADAPTER_REPO" "$OUT/adapter" "$ADAPTER_DIR"
  SERVE+=(--enable-lora --max-lora-rank "${BG_MAX_LORA_RANK:-64}" --lora-modules "$LORA_NAME=$OUT/adapter/$ADAPTER_DIR")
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

# 3. Score. run_eval's own exit status is this script's.
ARGS=(--base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" "${EVAL_MODE[@]}" --anchor local
      --out "$OUT/results_$MODE.json")
for f in "${EVAL_FILES[@]}"; do ARGS+=(--eval-file "$OUT/data/$f"); done
run "$PYTHON" -m boundary_glimmer.eval.run_eval "${ARGS[@]}" "$@"
