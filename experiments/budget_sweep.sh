#!/usr/bin/env bash
# Accuracy vs hard per-query token cap on validation[:300], seed 0: gated width-1 beam K=3 with V_theta,
# and Qwen greedy under the same caps. CAPS starts at B_token (2511, mean C(q) of greedy GPT-4o).
# FIXES holds optional method flags (empty by default).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SPLIT=${SPLIT:-"validation[:300]"}
DP=${DP:-0.1}
DA=${DA:-0.1}
CAPS=${CAPS:-"2511 5000 10000 20000 40000"}
GREEDY_CAPS=${GREEDY_CAPS:-"2511 5000"}
FIXES=${FIXES-}
OUT=${OUT:-results/budget_hard}
source experiments/_shards.sh

common=(--method beam --scorer vtheta --K 3 --beam-width 1 --sampling diverse --gate either
        --gate-value 0.33 --gate-entropy 0.08 --delta-prune $DP --delta-abort $DA --split "$SPLIT" --seed 0
        --hard-budget $FIXES)
for cap in $CAPS; do
  run_sharded $OUT/beam_K3_hardcap${cap}.jsonl "${common[@]}" --max-query-tokens $cap
done
for cap in $GREEDY_CAPS; do
  run_sharded $OUT/greedy_hardcap${cap}.jsonl --method greedy --split "$SPLIT" --hard-budget --max-query-tokens $cap
done

$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
