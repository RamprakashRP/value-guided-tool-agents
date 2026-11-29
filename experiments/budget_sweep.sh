#!/usr/bin/env bash
# Accuracy vs per-query token cap on validation[:300], seed 0: gated width-1 beam K=3 with V_theta,
# with and without the method fixes. CAPS starts at B_token (2511, mean C(q) of greedy GPT-4o).
# FIXES holds the run_search flags chosen by v2_ablation.sh (empty string = no fixes).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SPLIT=${SPLIT:-"validation[:300]"}
DP=${DP:-0.1}
DA=${DA:-0.1}
CAPS=${CAPS:-"2511 5000 10000 20000"}
FIXES=${FIXES-"--loop-prune --finish-branch --answer-select vote"}
OUT=results/budget_sweep
source experiments/_shards.sh

common=(--method beam --scorer vtheta --K 3 --beam-width 1 --sampling diverse --gate either
        --gate-value 0.33 --gate-entropy 0.08 --delta-prune $DP --delta-abort $DA --split "$SPLIT" --seed 0)
for cap in $CAPS; do
  run_sharded $OUT/beam_K3_cap${cap}.jsonl "${common[@]}" --max-query-tokens $cap
  if [[ -n "$FIXES" ]]; then
    run_sharded $OUT/beam_K3_cap${cap}_fixes.jsonl "${common[@]}" --max-query-tokens $cap $FIXES
  fi
done

$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
