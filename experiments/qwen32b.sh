#!/usr/bin/env bash
# Qwen2.5-32B with the same harness, V_theta and search settings as the 7B final test (v2_test.sh).
# STAGE=check: greedy on the first 50 test questions (compare with 7B greedy on the same 50).
# STAGE=full:  greedy + gated beam K3 W1 at the 20k hard cap, 3 seeds, on validation[:300].
# Expects one Ollama server per GPU (OLLAMA_NUM_PARALLEL=2); shards alternate between them.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen2.5:32b}
STAGE=${STAGE:-check}
SPLIT=${SPLIT:-"validation[:300]"}
CAP=${CAP:-20000}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/qwen32b}
export SHARDS=${SHARDS:-4}
export OLLAMA_BASE_URLS=${OLLAMA_BASE_URLS:-"http://127.0.0.1:11500/v1 http://127.0.0.1:11501/v1"}
source experiments/_shards.sh

if [[ "$STAGE" == check ]]; then
  run_sharded $OUT/check_greedy.jsonl --method greedy --model $MODEL --split "$SPLIT" --limit 50 --seed 0
  $PY -m experiments.summarize "$OUT/check_greedy*.jsonl"
  exit
fi

run_sharded $OUT/greedy.jsonl --method greedy --model $MODEL --split "$SPLIT" --seed 0
for seed in $SEEDS; do
  run_sharded $OUT/beam_K3_W1_cap${CAP}_s${seed}.jsonl --method beam --beam-width 1 --model $MODEL \
    --split "$SPLIT" --seed $seed --scorer vtheta --K 3 --sampling diverse --gate either \
    --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1 \
    --max-query-tokens $CAP --hard-budget
done

$PY -m experiments.summarize "$OUT/greedy*.jsonl" "$OUT/beam*.jsonl" --csv $OUT/summary.csv
