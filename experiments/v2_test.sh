#!/usr/bin/env bash
# Test runs on validation[:300] at the dollar-budget cap: gated beam/MCTS/PHS with V_theta, 3 seeds.
# CAP=20000 keeps every query below GPT-4o greedy's $/query at $0.30/M Qwen pricing; BUDGET="--hard-budget"
# checks the cap before every call. FIXES holds optional method flags (v2_ablation.sh found none helped).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SPLIT=${SPLIT:-"validation[:300]"}
DP=${DP:-0.1}
DA=${DA:-0.1}
CAP=${CAP:-20000}
BUDGET=${BUDGET-"--hard-budget"}
FIXES=${FIXES-}
SEEDS=${SEEDS:-"0 1 2"}
KS=${KS:-"3"}
OUT=results/v2_test
source experiments/_shards.sh

for seed in $SEEDS; do
  for k in $KS; do
    common=(--split "$SPLIT" --seed $seed --scorer vtheta --K $k --sampling diverse --gate either
            --gate-value 0.33 --gate-entropy 0.08 --delta-prune $DP --delta-abort $DA --max-query-tokens $CAP
            $BUDGET $FIXES)
    run_sharded $OUT/beam_K${k}_W1_cap${CAP}_s${seed}.jsonl --method beam --beam-width 1 "${common[@]}"
    run_sharded $OUT/mcts_K${k}_N3_cap${CAP}_s${seed}.jsonl --method mcts --N 3 "${common[@]}"
    run_sharded $OUT/phs_K${k}_cap${CAP}_s${seed}.jsonl --method phs "${common[@]}"
  done
done

$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
