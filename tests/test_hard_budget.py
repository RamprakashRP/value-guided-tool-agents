"""--hard-budget keeps C(q) within the per-query cap, forced finish included."""

from __future__ import annotations

import pytest

from agent.search import beam_search, mcts_search, phs_search
from agent.search.common import MockPolicy, RandomScorer, SearchConfig, SearchContext
from envs.hotpot_env import HotpotEnv

CONTEXT = {
    "Scott Derrickson": ["Scott Derrickson (born July 16, 1966) is an American director.", "He lives in LA."],
    "Ed Wood": ["Edward Davis Wood Jr. was an American filmmaker.", "Wood was born in New York."],
    "Doctor Strange (2016 film)": ["Doctor Strange is a 2016 film directed by Scott Derrickson."],
}
METHODS = {"beam": beam_search, "mcts": mcts_search, "phs": phs_search}


def run(method, cap, seed, hard, k=3):
    policy = MockPolicy(list(CONTEXT), answers=list(CONTEXT) + ["yes", "no"], seed=seed, finish_rate=0.05)
    config = SearchConfig(k=k, n_sims=3, max_query_tokens=cap, seed=seed, gate="either", hard_budget=hard)
    ctx = SearchContext("Were Scott Derrickson and Ed Wood of the same nationality?", HotpotEnv(CONTEXT),
                        policy, RandomScorer(seed), config, task_id="q", ground_truth="yes")
    return METHODS[method](ctx)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("cap", [900, 1500, 2511, 5000])
@pytest.mark.parametrize("k", [1, 3])
def test_hard_budget_never_exceeds_cap(method, cap, k):
    for seed in range(8):
        result = run(method, cap, seed, hard=True, k=k)
        assert result.ledger.total <= cap, (method, cap, k, seed, result.ledger.total)


def test_soft_budget_can_overshoot_and_hard_still_answers():
    soft = [run("beam", 1500, s, hard=False).ledger.total for s in range(8)]
    assert max(soft) > 1500
    hard = [run("beam", 2511, s, hard=True) for s in range(8)]
    assert sum(r.final_answer is not None for r in hard) >= 6
