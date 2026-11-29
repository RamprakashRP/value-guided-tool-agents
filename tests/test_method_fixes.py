"""Loop pruning, finish-step branching and V-weighted answer voting (all off by default)."""

from __future__ import annotations

import json

from agent.search import beam_search
from agent.search.common import Candidate, ConstantScorer, Node, SearchConfig, SearchContext
from envs.hotpot_env import HotpotEnv

CONTEXT = {
    "Scott Derrickson": ["Scott Derrickson (born July 16, 1966) is an American director.", "He lives in LA."],
    "Ed Wood": ["Edward Davis Wood Jr. was an American filmmaker.", "Wood was born in New York."],
}


def cand(tool, **args):
    return Candidate(tool_name=tool, arguments=args, raw_arguments=json.dumps(args), thought="",
                     call_id=f"c-{tool}", prompt_tokens=100, completion_tokens=10)


class ScriptedPolicy:
    """Greedy calls (temperature 0) return `greedy`; sampled calls cycle through `alternatives`."""

    def __init__(self, greedy, alternatives):
        self.greedy, self.alternatives, self.calls, self._i = greedy, alternatives, 0, 0

    def sample(self, messages, temperature, seed):
        self.calls += 1
        if temperature == 0.0:
            return self.greedy()
        self._i += 1
        return self.alternatives[(self._i - 1) % len(self.alternatives)]()


def make_ctx(policy, value=0.9, **cfg):
    config = SearchConfig(**{"k": 3, "max_query_tokens": None, "gate": "either", "gate_value": 0.33,
                             "gate_entropy": 0.08, **cfg})
    return SearchContext("Were Scott Derrickson and Ed Wood of the same nationality?", HotpotEnv(CONTEXT),
                         policy, ConstantScorer(value), config, task_id="q", ground_truth="yes")


def expand_twice(loop_prune):
    policy = ScriptedPolicy(lambda: cand("search", entity="Ed Wood"),
                            [lambda: cand("search", entity="Scott Derrickson"), lambda: cand("finish", answer="yes")])
    ctx = make_ctx(policy, loop_prune=loop_prune)
    first = ctx.expand(ctx.root(), k=1)[0]
    before = policy.calls
    kids = ctx.expand(first)
    return ctx, kids, policy.calls - before


def test_repeated_greedy_action_forces_branch_and_is_pruned():
    ctx, kids, calls = expand_twice(loop_prune=True)
    assert calls == 3
    loops = [c for c in kids if c.is_loop]
    assert len(loops) == 1 and loops[0].steps[-1].action_input == {"entity": "Ed Wood"}
    kept = ctx.prune(kids)
    assert loops[0] not in kept and len(kept) == 2
    assert ctx.ledger.pruned_tokens > 0


def test_loop_prune_off_keeps_old_behaviour():
    ctx, kids, calls = expand_twice(loop_prune=False)
    assert calls == 1
    assert ctx.prune(kids) == kids


def test_repeated_lookup_with_new_observation_is_not_a_loop():
    steps = iter([cand("search", entity="Ed Wood"), cand("lookup", keyword="Wood"), cand("lookup", keyword="Wood")])
    ctx = make_ctx(ScriptedPolicy(lambda: next(steps), [lambda: cand("finish", answer="yes")]), loop_prune=True)
    node = ctx.root()
    for _ in range(3):
        node = ctx.expand(node, k=1)[0]
    assert node.steps[-1].observation != node.steps[-2].observation
    assert not node.is_loop


def test_finish_branch_branches_on_greedy_finish():
    for flag, expected in ((False, 1), (True, 3)):
        policy = ScriptedPolicy(lambda: cand("finish", answer="no"), [lambda: cand("search", entity="Ed Wood")])
        ctx = make_ctx(policy, finish_branch=flag)
        child = ctx.expand(ctx.root(), k=1)[0]
        child.done = False
        before = policy.calls
        ctx.expand(child)
        assert policy.calls - before == expected


def finished(node_id, answer, value):
    return Node(node_id=node_id, steps=[], messages=[], env_state=None, value=value, done=True, final_answer=answer)


def test_vote_sums_values_over_normalized_answers():
    nodes = [finished(1, "Yes", 0.4), finished(2, "yes.", 0.35), finished(3, "no", 0.6)]
    assert SearchContext._vote(nodes).node_id == 1
    assert SearchContext._vote([finished(1, "Yes", 0.4), finished(3, "no", 0.6)]).node_id == 3


def test_beam_with_all_fixes_answers():
    policy = ScriptedPolicy(lambda: cand("search", entity="Ed Wood"),
                            [lambda: cand("finish", answer="yes"), lambda: cand("finish", answer="Yes")])
    ctx = make_ctx(policy, loop_prune=True, finish_branch=True, answer_select="vote", beam_width=1)
    result = beam_search(ctx)
    assert result.final_answer.lower() == "yes" and result.trajectory.is_correct
    assert result.ledger.total == 110 * policy.calls
