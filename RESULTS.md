# Track B Results: Value-Guided Search

All runs use HotpotQA `distractor`, ReAct with the same prompt and tools as `rollout_runner.py`, exact-match (EM) scoring, and V_theta from `data/value_model.joblib`. Test set is `validation[:300]` (the same questions as the GPT-4o baseline); tuning used `validation[300:450]`. Token counts follow Eq. 1: C(q) includes every call made for a question, including pruned branches and forced finishes.

## Headline

**Qwen2.5-32B with V_theta-guided beam search or MCTS matches GPT-4o greedy (about 51.5% vs 51.7% EM) at equal or lower dollar cost.** With Qwen2.5-7B, search adds only 1–3 points (not significant) and the gap to GPT-4o stays at about 15 points. At GPT-4o's token budget (B_token = 2511 tokens/question), search makes 7B worse than greedy.

| Model + method | EM | Tokens / question | $ / 1k questions | Notes |
|---|---|---|---|---|
| GPT-4o greedy (Track A) | **51.7%** | 2,511 | ~7.03 | 95% CI about [46.0, 57.3] |
| Qwen 32B MCTS K3 N3 | **51.7%** | 9,637 | 1.93–7.71 | +4.0 over 32B greedy, CI [+1.0, +7.2] |
| Qwen 32B beam K3 | **51.5%** | 7,932 | 1.59–6.35 | +3.8 over 32B greedy, CI [+0.7, +7.0] |
| Qwen 32B PHS K3 | 49.1% | 9,335 | 1.87–7.47 | +1.5, CI [−1.9, +4.6] |
| Qwen 32B greedy | 47.7% | 4,315 | 0.86–3.45 | |
| Qwen 7B beam K3 | 37.0% | 8,350 | 0.35–2.50 | +3.0 over 7B greedy, CI [−0.4, +6.3] |
| Qwen 7B MCTS K3 N3 | 36.2% | 11,495 | 0.48–3.45 | +2.2, CI [−1.0, +5.6] |
| Qwen 7B PHS K3 | 35.3% | 10,739 | 0.45–3.22 | +1.3, CI [−2.0, +4.8] |
| Qwen 7B greedy | 34.0% | 4,048 | 0.17–1.21 | |
| Qwen 7B LATS K5 N3 (baseline) | 26.3% | 10,002 | 0.42–3.00 | LLM self-evaluation instead of V_theta |

- Search rows: 3 seeds each, 20,000-token hard cap per question. Gated width-1 beam / MCTS / PHS with diverse sampling, K = 3, delta_prune = delta_abort = 0.1 (picked on the tuning split).
- 32B numbers are on the 298 questions every 32B and 7B run completed (two questions hit Ollama's "token repeat limit" error in some 32B runs). The 32B summary CSV, which uses all completed questions per run, gives 51.1 / 51.5 / 48.8 / 47.5.
- Confidence intervals: 95% paired bootstrap over questions (averaging the 3 seeds per question).
- Dollar costs are estimates. GPT-4o: $2.50/M input and $10/M output, assuming ~96% of tokens are prompt tokens (to confirm from Track A logs). Qwen 7B: $0.04–0.30/M; Qwen 32B: $0.20–0.80/M (cheap host vs Together-style pricing).

## Findings

1. **Model size matters more than the search method.** The same search on 32B scores 14–15 points higher than on 7B (CIs about [+9, +20]).
2. **Search helps 32B but not 7B.** On 32B, beam and MCTS gain about 4 points over greedy with CIs excluding zero; on 7B every gain is within noise. Seed spread is also smaller on 32B (about 1 point vs up to 3.6 on 7B).
3. **Beam is the best search method.** It matches MCTS accuracy with about 20% fewer tokens; PHS is consistently the weakest of the three.
4. **V_theta beats LLM self-evaluation.** LATS is about 10 points below V_theta-guided search on 7B at similar or higher cost.
5. **Search does not pay off at GPT-4o's token budget (7B).** With a hard cap of 2511 tokens, 7B greedy scores 26.0% and beam 18.3%: branching uses up the budget before an answer is reached.
6. **The 7B limit is the model, not the search.** On 7B, only 42.3% of test questions are answered correctly by any of 3 beam seeds, and majority voting saturates around 38%, so better answer selection cannot reach GPT-4o. On 32B, 55.7% are correct in at least one beam seed, so a better selector could push past GPT-4o.
7. **GPU runs are not bit-for-bit reproducible.** Re-running the identical 7B beam config gave the same answer on 250 of 300 questions (34.7% vs 34.3%), so single-seed differences of 2–3 points are noise. All headline numbers average 3 seeds.

## 7B details

### Per-question budget (beam K3, seed 0, hard cap, 300 test questions)

| Hard cap (tokens/question) | 2,511 | 5,000 | 10,000 | 20,000 | 40,000 |
|---|---|---|---|---|---|
| Beam EM | 18.3% | 24.7% | 33.7% | 34.3% | 38.3% |
| Beam mean tokens | 1,724 | 3,699 | 6,064 | 8,416 | 10,495 |
| Greedy EM (same cap) | 26.0% | 35.3% | | | |

The hard cap was never exceeded (max C(q) 2,029 at the 2,511 cap and 39,315 at the 40,000 cap). Single-seed numbers; see finding 7 for noise.

An earlier soft cap (checked only between expansions, so it overshoots) gave 27.3 / 31.7 / 35.7 / 38.3% at 2,511 / 5,000 / 10,000 / 20,000 (`results/budget_sweep`).

### Branching factor K and simulations N (seed 0, old soft cap 7,533)

| | K = 2 | K = 3 (3 seeds) | K = 5 |
|---|---|---|---|
| Beam | 36.3% | 33.9% | 30.7% |
| MCTS (N = 3) | 35.3% | 33.7% | 32.0% |
| PHS | 34.7% | 33.9% | 30.7% |

MCTS K3 with N = 5 scored 32.3%. Larger trees do not help 7B.

### Scorer ablation (beam K3, seed 0, soft cap 7,533)

| Scorer | EM |
|---|---|
| V_theta | 33.9% (3-seed mean) |
| Random | 34.3% |
| Hand-written heuristic | 36.0% |

On 7B the scorer barely matters because most trees contain at most one finished answer, so there is little to choose between. V_theta's AUC on finished search nodes is about 0.69.

### Method fixes (tuning split, beam K3, cap 20,000 soft)

| Variant | EM |
|---|---|
| No fixes | 44.0% |
| + loop pruning | 42.7% |
| + loop pruning + branching at the finish step | 42.0% |
| + all three, with V-weighted answer voting | 44.0% |

None helped, so they are off in all final runs (`--loop-prune`, `--finish-branch`, `--answer-select vote` remain available).

### Tuning (beam K3, `validation[300:450]`)

delta_prune ∈ {0.05, 0.1, 0.2} × delta_abort ∈ {0.1, 0.2, 0.3}: best was 0.1 / 0.1 at 41.3%; all nine settings fell between 35.3% and 41.3%.

## Setup

- Qwen2.5-7B and Qwen2.5-32B Instruct through Ollama (default 4-bit weights), context 4096, on 2× RTX 4090 (tml2.cs.uwaterloo.ca). Greedy on the GPU server matches the Mac run (16/20 identical trajectories in a parity check).
- Ollama's "token repeat limit" 500 errors are retried with a different seed (failed attempts are charged to C(q)); a question that still fails is skipped and logged.

## Reproducing

```bash
SHARDS=4 bash experiments/v2_test.sh                # 7B beam/MCTS/PHS, 20k hard cap, 3 seeds
SHARDS=4 bash experiments/extra_sweep.sh            # 7B greedy, scorer ablation, K/N
OUT=results/budget_hard bash experiments/budget_sweep.sh
STAGE=full bash experiments/qwen32b.sh              # 32B greedy + beam
bash experiments/qwen32b_tree.sh                    # 32B MCTS + PHS
python -m experiments.summarize "results/qwen32b/*.jsonl"
```

Summary tables are committed under `results/*/summary.csv`. The per-question JSONL files (trajectories, value logs) are not in git; ask Parthiv for the archive.

## Open questions for Track A

- **Per-question GPT-4o results on `validation[:300]`:** needed for a paired significance test against GPT-4o (right now we only compare against the 51.7% average).
- **GPT-4o prompt vs completion token split:** the $7.03 per 1k questions assumes 96% prompt tokens.
- **Which split gave 37–40% Qwen-7B greedy?** Track A's own `val_rollouts.jsonl` (7B greedy on the same `validation[:300]`) scores 34.7% with 3,915 tokens/question, matching our 34.0% / 4,048 (87 questions correct in both, 17 only in Track A's run, 15 only in ours). So 37–40% likely comes from `train[:500]`, which is mostly easy/medium questions; validation is all "hard". V_theta is fit on the training rollouts only; `val_rollouts.jsonl` is used only for its AUC/ECE report, so the test questions did not leak into V_theta.
