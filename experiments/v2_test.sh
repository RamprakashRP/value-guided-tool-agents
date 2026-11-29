#!/usr/bin/env bash
# Test runs on validation[:300] with the method fixes picked by v2_ablation.sh.
# FIXES holds the extra run_search flags, e.g. FIXES="--loop-prune --finish-branch --answer-select vote".
# Same gate, DP/DA and seeds as test_sweep.sh, so results compare directly with results/test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SPLIT=${SPLIT:-"validation[:300]"}
DP=${DP:-0.1}
DA=${DA:-0.1}
CAP=${CAP:-20000}
FIXES=${FIXES:?set FIXES to the run_search flags chosen by v2_ablation.sh}
SEEDS=${SEEDS:-"0 1 2"}
KS=${KS:-"3"}
OUT=results/v2_test
source experiments/_shards.sh

for seed in $SEEDS; do
  for k in $KS; do
    common=(--split "$SPLIT" --seed $seed --scorer vtheta --K $k --sampling diverse --gate either
            --gate-value 0.33 --gate-entropy 0.08 --delta-prune $DP --delta-abort $DA --max-query-tokens $CAP $FIXES)
    run_sharded $OUT/beam_K${k}_W1_s${seed}.jsonl --method beam --beam-width 1 "${common[@]}"
    run_sharded $OUT/mcts_K${k}_N3_s${seed}.jsonl --method mcts --N 3 "${common[@]}"
    run_sharded $OUT/phs_K${k}_s${seed}.jsonl --method phs "${common[@]}"
  done
done

$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
