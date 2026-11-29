#!/usr/bin/env bash
# Qwen2.5-32B MCTS and PHS with the same settings as the 7B final test (v2_test.sh); companion to qwen32b.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-qwen2.5:32b}
SPLIT=${SPLIT:-"validation[:300]"}
CAP=${CAP:-20000}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/qwen32b}
export SHARDS=${SHARDS:-4}
export OLLAMA_BASE_URLS=${OLLAMA_BASE_URLS:-"http://127.0.0.1:11500/v1 http://127.0.0.1:11501/v1"}
source experiments/_shards.sh

for seed in $SEEDS; do
  common=(--model $MODEL --split "$SPLIT" --seed $seed --scorer vtheta --K 3 --sampling diverse --gate either
          --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1
          --max-query-tokens $CAP --hard-budget)
  run_sharded $OUT/mcts_K3_N3_cap${CAP}_s${seed}.jsonl --method mcts --N 3 "${common[@]}"
  run_sharded $OUT/phs_K3_cap${CAP}_s${seed}.jsonl --method phs "${common[@]}"
done

$PY -m experiments.summarize "$OUT/greedy*.jsonl" "$OUT/beam*.jsonl" "$OUT/mcts*.jsonl" "$OUT/phs*.jsonl" \
  --csv $OUT/summary.csv
