# Report split (proposal, not yet agreed)

Report due Dec 15, 2026. Limit: 8 pages excluding references. Written in `project/project.tex`, compiled on Overleaf.

| Section | Pages | Who |
|---|---|---|
| Abstract | - | Parthiv (drafted last) |
| 1. Introduction | 1 | Ramprakash |
| 2. Related work | 0.75 | Ramprakash; Parthiv adds one paragraph on search for LLM agents (ReAct, Tree of Thoughts, LATS) |
| 3. Background and problem setup: HotpotQA, the tools, the token cost definition (Eq. 1), GPT-4o baseline and B_token | 0.75 | Ramprakash |
| 4. Value model V_theta: features, training data, calibration results | 1 | Ramprakash |
| 5. Value-guided search: beam, MCTS, PHS, gating, pruning and abort, hard budget, pseudocode | 1.25 | Parthiv |
| 6. Experiments: setup, main table, budget curve, ablations, 7B vs 32B | 2.25 | Parthiv |
| 7. Discussion and limitations | 0.5 | Parthiv |
| 8. Conclusion | 0.25 | Parthiv drafts, both edit |
| Acknowledgement and AI-use declaration | - | Both |

Totals: Ramprakash about 3.5 pages, Parthiv about 4.25 pages plus the figures (cost vs accuracy, budget curve).

## Alternatives

- Parthiv also takes the introduction (Ramprakash about 2.5 pages, Parthiv about 5.25).
- Ramprakash takes the discussion and conclusion (Ramprakash about 4.25 pages, Parthiv about 3.5).

## Needed from Ramprakash for sections 6 and 7

- GPT-4o per-question results on `validation[:300]` (for a paired test against GPT-4o).
- GPT-4o prompt vs completion token split (the dollar estimate currently assumes 96% prompt tokens).
- The number of training rollouts and the split used to fit V_theta, as they should be stated in the report.

Results to write from: `RESULTS.md` in the repo root.
