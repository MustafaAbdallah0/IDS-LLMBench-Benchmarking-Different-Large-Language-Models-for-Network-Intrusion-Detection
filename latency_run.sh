#!/usr/bin/env bash
# Controlled latency run: ONE machine, ONE worker, same 100 flows for every model, retrieval mode.
# Never touches your main results: everything is written inside ./ids_bench_latency (scratch copy).
#
# Usage (from your benchmark folder, next to bench.py and data/):
#   export GENAI_API_KEY=...                 # via read -s, never typed on the command line
#   nohup bash latency_run.sh > latency.log 2>&1 &
# Re-running continues where it stopped (finished flows are skipped).
# Optional: MODELS="a b c" bash latency_run.sh   to override the model list.

set -u
SRC="$(pwd)"
WORK="$SRC/ids_bench_latency"
SENTINEL="${SENTINEL:-gemma4:26b-a4b}"   # fast model, timed before and after to detect drift in server load
N=100                            # flows per model: the same random sample as the 100-flow screen (--limit 100, seed 0)
RPM="${RPM:-15}"                 # below the shared limit so no 429 pauses; spacing between calls is not counted as latency
DEFAULT_MODELS="gemma4:26b-a4b llama4:latest mistral:latest phi4:latest gemma3:27b qwen2.5:72b llama3.3:70b llama3.1:70b-instruct-q4_K_M gpt-oss:latest gpt-oss:120b qwen3:1.7b qwen3:8b qwen3.8:27b qwen3:14b qwen3:4b qwen3:30b qwen3:32b"
MODELS="${MODELS:-$DEFAULT_MODELS}"

[ -z "${GENAI_API_KEY:-}" ] && { echo "GENAI_API_KEY is not set (use: read -s -p 'Key: ' GENAI_API_KEY; export GENAI_API_KEY)"; exit 1; }
[ -f "$SRC/bench.py" ] && [ -f "$SRC/data/splits.csv" ] && [ -f "$SRC/data/IDS2025.csv" ] || { echo "run this next to bench.py with data/IDS2025.csv and data/splits.csv"; exit 1; }
mkdir -p "$WORK"/main "$WORK"/pre "$WORK"/post
for d in main pre post; do
  cp -n "$SRC/bench.py" "$WORK/$d/bench.py"
  [ -e "$WORK/$d/data" ] || ln -s "$SRC/data" "$WORK/$d/data"
done

run_one () {      # $1 = folder, $2 = model, $3 = flows
  local dir="$1" model="$2" n="$3" mt=""
  case "$model" in qwen3*|deepseek-r1*|gpt-oss*|qwq*) mt="--max-tokens 8192";; esac    # same cap as the main runs
  echo "[$(date +%H:%M:%S)] $dir  $model  ($n flows)"
  ( cd "$WORK/$dir" && python3 bench.py run --models "$model" --mode retrieval --splits test --limit "$n" \
      --workers 1 --rpm "$RPM" --timeout 1200 $mt )
}

echo "controlled latency run started $(date)  models: $MODELS"
run_one pre "$SENTINEL" 30
for m in $MODELS; do run_one main "$m" "$N"; done
run_one post "$SENTINEL" 30
echo "finished $(date)"
echo "next:  python3 latency_summary.py --dir $WORK"