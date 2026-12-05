# Track B Results: Value-Guided Search

All runs use HotpotQA `distractor`, ReAct with the same prompt and tools as `rollout_runner.py`, exact-match (EM) scoring, and V_theta from `data/value_model.joblib`. Test set is `validation[:300]` (the same questions as the GPT-4o baseline); tuning used `validation[300:450]`. Token counts follow Eq. 1: C(q) includes every call made for a question, including pruned branches and forced finishes.

Every number below is printed by `python -m experiments.report_figs` from the per-question JSONL files. The report is in `project/project.tex`.

## Headline

**Qwen2.5-32B with V_theta-guided beam search or MCTS reaches the same accuracy as GPT-4o greedy (51.5% and 51.7% vs 51.7% EM). Its estimated dollar cost is between 8% and about 100% of GPT-4o's, depending on the hosting price.** With Qwen2.5-7B, search adds 1–3 points (not significant) and the gap to GPT-4o stays at about 15 points. At GPT-4o's token budget (B_token = 2,511 tokens per question), search makes 7B worse than greedy.

| Model + method | EM (± std over 3 seeds) | Gain over same-model greedy (95% CI) | Tokens / question | $ / 1k questions |
|---|---|---|---|---|
| GPT-4o greedy (Track A) | **51.7%** | | 2,511 | ~7.03 |
| Qwen 32B MCTS K3 N3 | **51.7% ± 0.9** | +4.0 [+1.0, +7.2] | 9,637 | 0.64–8.67 |
| Qwen 32B beam K3 | **51.5% ± 0.7** | +3.8 [+0.7, +7.0] | 7,932 | 0.53–7.14 |
| Qwen 32B PHS K3 | 49.1% ± 0.2 | +1.5 [−1.8, +4.7] | 9,335 | 0.62–8.40 |
| Qwen 32B greedy | 47.7% | | 4,315 | 0.30–3.88 |
| Qwen 7B beam K3 | 37.0% ± 2.0 | +3.0 [−0.4, +6.4] | 8,350 | 0.35–1.67 |
| Qwen 7B MCTS K3 N3 | 36.2% ± 0.8 | +2.2 [−1.0, +5.6] | 11,495 | 0.48–2.30 |
| Qwen 7B PHS K3 | 35.3% ± 1.0 | +1.3 [−2.1, +4.8] | 10,739 | 0.45–2.15 |
| Qwen 7B greedy | 34.0% | | 4,048 | 0.17–0.81 |

- **Search rows:** 3 seeds each, 20,000-token hard cap per question. Gated width-1 beam / MCTS / PHS with diverse sampling, K = 3, delta_prune = delta_abort = 0.1 (picked on the tuning split).
- **Greedy rows:** 1 run, with the default 7,533-token soft cap (see "Checks on the comparison").
- **32B rows** use the 298 questions every 32B and 7B run completed (two questions hit Ollama's "token repeat limit" error in some 32B runs).
- **Confidence intervals:** 95% paired bootstrap over questions (averaging the 3 seeds per question).
- **Against GPT-4o** only the total (155/300) is available, so the comparison is unpaired: 32B beam minus GPT-4o is −0.2 [−7.9, +7.6], 32B MCTS +0.0 [−7.9, +7.7], 7B beam −14.7 [−22.3, −7.1].
- **Dollar costs are estimates** from measured prompt and completion tokens.
  - GPT-4o: $2.50/M input, $10/M output (OpenAI list price), assuming 96% prompt tokens (to confirm from Track A logs). Pricing every token as input gives a lower bound of $6.28.
  - Qwen: lowest and highest hosted prices in LiteLLM's price file on Dec 5, 2026. 7B: $0.04/$0.10 (DeepInfra) to $0.20 (Fireworks). 32B: $0.06/$0.20 (Nebius) to $0.90 (Fireworks).
  - Break-even: 32B beam costs less than GPT-4o at any flat price below $0.89/M ($0.79 against the lower bound); 32B MCTS below $0.73/M ($0.65).

## Findings

1. **Model size matters more than the search method.** The same method on 32B scores 13–15 points higher than on 7B (CIs about [+8, +21]).
2. **Search gains about 4 points on 32B and 1–3 on 7B.** On 32B the beam and MCTS intervals exclude zero; on 7B none does. Part of this depends on the cap difference between greedy and search (see below).
3. **Beam is the cheapest search at the same accuracy.** It matches MCTS with about 20% fewer tokens; PHS is the weakest of the three on both models.
4. **The gain comes mostly from questions where greedy never answers.** Greedy uses all 8 steps without calling `finish` on 56 of 300 questions (7B) and 41 of 298 (32B). Search recovers 15–22% of those. On questions greedy does answer, search is slightly worse on 7B (−1.7 points of total EM for beam) and slightly better on 32B (+0.4).
5. **We find no evidence that the learned scorer matters on 7B.** At the 7,533 cap, beam with V_theta scores 35.3%, with random scores 34.3%, and with a hand-written heuristic 36.0% (seed 0; differences within ±5). Trees rarely contain two finished answers to choose between (2% of beam trees, 24% of MCTS trees), and V_theta's AUC on finished nodes is 0.64 on 7B and 0.54–0.57 on 32B.
6. **LATS scores lower at the same cap.** With K = 5, N = 3 and the 7,533 soft cap, LATS gets 26.3% against 32.0% for V_theta MCTS with the same K and N (+5.7 [+1.0, +10.7]). LATS branches at every node and spends 18% of its tokens on self-evaluation, so it hits the cap on 75% of questions.
7. **Search does not pay off at GPT-4o's token budget (7B).** With a hard cap of 2,511 tokens, 7B greedy scores 26.0% and beam 18.3%. No run in the table meets the proposal's criterion of mean C(q) ≤ B_token.
8. **Larger K hurts at a fixed cap.** At the 7,533 cap, K = 5 is 4.3 points below K = 2 averaged over the three methods ([−7.0, −1.8]).
9. **GPU runs are not bit-for-bit reproducible.** Re-running the identical 7B beam config gave the same answer on 250 of 300 questions (34.7% vs 34.3%), so single-seed differences of 2–3 points are noise.
10. **Headroom.** At least one of the 3 beam seeds is correct on 42.3% of questions for 7B and 55.7% for 32B.

## Checks on the comparison

- **Cap mismatch.** Greedy ran with a 7,533-token soft cap and search with a 20,000-token hard cap. Greedy hit its cap on 12 questions (7B) and 26 (32B). Excluding those questions, the gain over greedy is +2.8 [−0.2, +5.9] for 32B beam and +3.3 [+0.4, +6.2] for 32B MCTS; for 7B, +2.5 [−0.9, +6.0] and +1.7 [−1.6, +5.1].
- **Same cap, 7B.** At the 7,533 soft cap, 7B search equals greedy: beam 33.9% ± 1.3, MCTS 33.7% ± 0.6, PHS 33.9% ± 1.8 (3 seeds) against 34.0%. There is no same-cap run for 32B.
- **Forced finishes.** When the cap is reached with no answer, search asks the best open branch to answer. This happens on 14–23% of questions, is correct about 10% of the time, and accounts for 1.3–2.6 points of EM. Greedy gets a forced finish only when it hits its token cap, not when it runs out of steps.
- **Removing both caveats needs one short run:** greedy for both models with the 20,000-token hard cap (about 20 minutes each on tml2).

## 7B details

### Per-question budget (beam K3, seed 0, hard cap, 300 test questions)

| Hard cap (tokens/question) | 2,511 | 5,000 | 10,000 | 20,000 | 40,000 |
|---|---|---|---|---|---|
| Beam EM | 18.3% | 24.7% | 33.7% | 34.3% | 38.3% |
| Beam mean tokens | 1,724 | 3,699 | 6,064 | 8,416 | 10,495 |
| Greedy EM (same cap) | 26.0% | 35.3% | | | |

The hard cap was never exceeded (max C(q) 2,029 at the 2,511 cap and 39,315 at the 40,000 cap). Single-seed numbers; each has a 95% interval of about ±5 points.

An earlier soft cap (checked only between expansions, so it overshoots) gave 27.3 / 31.7 / 35.7 / 38.3% at 2,511 / 5,000 / 10,000 / 20,000 (`results/budget_sweep`).

### Branching factor K and simulations N (seed 0, soft cap 7,533)

| | K = 2 | K = 3 | K = 5 |
|---|---|---|---|
| Beam | 36.3% | 35.3% | 30.7% |
| MCTS (N = 3) | 35.3% | 33.3% | 32.0% |
| PHS | 34.7% | 36.0% | 30.7% |

MCTS K3 with N = 5 scored 32.3%. The 3-seed means at K = 3 are 33.9 / 33.7 / 33.9%.

### Method fixes (beam K3, seed 0, soft caps)

| Split | Cap | No fixes | Loop pruning + finish branching + answer vote |
|---|---|---|---|
| Tuning (150 questions) | 20,000 | 44.0% | 44.0% |
| Test (300 questions) | 20,000 | 38.3% | 37.0% |
| Test | 10,000 | 35.7% | 33.0% |
| Test | 5,000 | 31.7% | 32.3% |
| Test | 2,511 | 27.3% | 25.3% |

None helped, so they are off in all final runs (`--loop-prune`, `--finish-branch`, `--answer-select vote` remain available).

### Tuning (beam K3, `validation[300:450]`)

delta_prune ∈ {0.05, 0.1, 0.2} × delta_abort ∈ {0.1, 0.2, 0.3}: best was 0.1 / 0.1 at 41.3%; all nine settings fell between 35.3% and 41.3%.

### Sampling

In a 20-question pilot, all 3 i.i.d. samples at temperature 0.7 were the same action in 55% of expansions (1.61 distinct actions on average). Diverse sampling gives 2.54 distinct actions in the pilot, and 2.7 (7B) and 2.3 (32B) per branched expansion in the final runs.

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
python -m experiments.report_figs                   # all numbers above and project/fig/cost_accuracy.pdf
```

Summary tables are committed under `results/*/summary.csv`. The per-question JSONL files (trajectories, value logs) are not in git; ask Parthiv for the archive.

## Open questions for Track A

- **Per-question GPT-4o results on `validation[:300]`:** needed for a paired test against GPT-4o (the unpaired interval is about ±8 points) and for GPT-4o's prompt/completion token split.
- **7B greedy on the test set:** Track A's `val_rollouts.jsonl` (7B greedy on `validation[:300]`) scores 34.7% with 3,915 tokens per question, matching our 34.0% / 4,048. V_theta is fit on the training rollouts only, so the test questions did not leak into it.
