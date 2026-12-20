#!/usr/bin/env bash
# run_all.sh - screen many models in zero-shot, few-shot and retrieval modes (Linux/macOS).
#
#   ./run_all.sh                              # standard models, 100 test flows each
#   ./run_all.sh -g reasoning -w 4            # reasoning models, 4 parallel workers
#   ./run_all.sh -M "gemma3:27b,llama3.3:70b" # your own model list (comma separated)
#   ./run_all.sh -m "retrieval zeroshot"      # only some modes
#   ./run_all.sh -l 0                         # all 1009 test flows (very long)
# Options: -g group (standard|reasoning|all)  -l limit  -w workers  -r requests/min
# Resumable: re-run the same command and finished flows are skipped.
set -u
GROUP="standard"; LIMIT=100; WORKERS=2; RPM=20; MODES="zeroshot fewshot retrieval"; MODELS=""
while getopts "g:l:w:r:m:M:" o; do
  case $o in
    g) GROUP=$OPTARG;; l) LIMIT=$OPTARG;; w) WORKERS=$OPTARG;; r) RPM=$OPTARG;;
    m) MODES=$OPTARG;; M) MODELS=$OPTARG;; *) exit 1;;
  esac
done
[ -z "${GENAI_API_KEY:-}" ] && { echo "Set GENAI_API_KEY first."; exit 1; }

STANDARD="gemma3:1b llama3.2:latest llama3.1:latest mistral:latest gemma3:12b phi4:latest gemma4:26b-a4b gemma3:27b llama4:latest llama3.1:70b-instruct-q4_K_M llama3.3:70b qwen2.5:72b"
REASONING="qwen3:1.7b qwen3:4b qwen3:8b deepseek-r1:1.5b deepseek-r1:7b qwen3:14b deepseek-r1:14b qwen3:30b qwen3:32b qwen3.8:27b deepseek-r1:32b qwq:latest gpt-oss:latest gpt-oss:120b qwq:32b-fp16"
# Left out on purpose: llava, qwen3-vl (vision), codellama, qwen3-coder, devstral-small-2 (code), medgemma.

if [ -n "$MODELS" ]; then LIST=${MODELS//,/ }
elif [ "$GROUP" = "reasoning" ]; then LIST=$REASONING
elif [ "$GROUP" = "all" ]; then LIST="$STANDARD $REASONING"
else LIST=$STANDARD; fi

python3 bench.py baseline
for m in $LIST; do
  for mode in $MODES; do
    echo; echo "=== $m | $mode | $(date +%H:%M) ==="
    extra=""; [ "$LIMIT" -gt 0 ] && extra="--limit $LIMIT"
    python3 bench.py run --models "$m" --mode "$mode" --splits test --workers "$WORKERS" --rpm "$RPM" $extra \
      || echo "!! $m $mode stopped early (message above); continuing"
  done
done
echo; python3 bench.py report --common
