#!/usr/bin/env bash
# Method fixes, one at a time, on the tuning split (disjoint from test), gated width-1 beam K=3, seed 0:
#   cap:        per-query cap raised to 20000 tokens (any query stays below GPT-4o's $/query at $0.30/M)
#   +loop:      prune branches that repeat an earlier step with the same observation
#   +finbranch: branch when the greedy action is finish()
#   +vote:      V-weighted vote over finished answers
# The cap-7533 reference is results/tune/beam_K3_W1_gate_dp0.1_da0.1 from tune.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SPLIT=${SPLIT:-"validation[300:450]"}
DP=${DP:-0.1}
DA=${DA:-0.1}
CAP=${CAP:-20000}
OUT=results/v2_ablation
source experiments/_shards.sh

common=(--method beam --scorer vtheta --K 3 --beam-width 1 --sampling diverse --gate either
        --gate-value 0.33 --gate-entropy 0.08 --delta-prune $DP --delta-abort $DA --split "$SPLIT"
        --max-query-tokens $CAP)

run_sharded $OUT/cap.jsonl "${common[@]}"
run_sharded $OUT/cap_loop.jsonl "${common[@]}" --loop-prune
run_sharded $OUT/cap_loop_finbranch.jsonl "${common[@]}" --loop-prune --finish-branch
run_sharded $OUT/cap_loop_finbranch_vote.jsonl "${common[@]}" --loop-prune --finish-branch --answer-select vote

$PY -m experiments.summarize "$OUT/*.jsonl" "results/tune/beam_K3_W1_gate_dp${DP}_da${DA}*.jsonl" \
  --csv $OUT/summary.csv
