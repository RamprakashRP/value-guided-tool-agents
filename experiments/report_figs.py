"""Numbers and figures for the project report (project/project.tex).

    python -m experiments.report_figs            # prints the numbers, writes project/fig/*.pdf

Reads the per-question JSONL files under results/ (not in git). Needs matplotlib,
which is not in requirements.txt: pip install matplotlib.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "project" / "fig"

B_TOKEN = 2511
GPT4O_EM = 51.7
# USD per 1M tokens (input, output). GPT-4o: OpenAI list price. Qwen: low / high hosted prices.
GPT4O_PRICE = (2.50, 10.00)
GPT4O_PROMPT_SHARE = 0.96  # assumed; Track A logged only the total
# Lowest and highest hosted prices listed in LiteLLM's model price file on 2026-12-05
# (endpoints past their deprecation date excluded): 7B DeepInfra / Fireworks, 32B Nebius / Fireworks.
PRICES = {
    "qwen2.5:7b": ((0.04, 0.10), (0.20, 0.20)),
    "qwen2.5:32b": ((0.06, 0.20), (0.90, 0.90)),
}
GPT4O_CORRECT, GPT4O_N = 155, 300  # 51.7% on validation[:300] (Track A)
SEARCH = {"beam": "beam_K3_W1", "mcts": "mcts_K3_N3", "phs": "phs_K3"}
LABEL = {"greedy": "Greedy", "beam": "Beam", "mcts": "MCTS", "phs": "PHS", "lats": "LATS"}


def load(base: str) -> Dict[str, dict]:
    rows = {}
    for path in sorted(glob.glob(str(RES / f"{base}.jsonl")) + glob.glob(str(RES / f"{base}.shard*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["task_id"]] = r
    if not rows:
        raise FileNotFoundError(base)
    return rows


def correct(run: Dict[str, dict], ids: Sequence[str]) -> np.ndarray:
    return np.array([float(run[t]["is_correct"]) for t in ids])


def boot_ci(x: np.ndarray, seed: int = 0, n: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def usd_per_1k(runs: List[Dict[str, dict]], ids: Sequence[str], price) -> float:
    p_in = np.mean([r[t]["prompt_tokens"] for r in runs for t in ids])
    p_out = np.mean([r[t]["completion_tokens"] for r in runs for t in ids])
    return (p_in * price[0] + p_out * price[1]) / 1e6 * 1000


def gpt4o_usd_per_1k(prompt_share: float = GPT4O_PROMPT_SHARE) -> float:
    per_token = prompt_share * GPT4O_PRICE[0] + (1 - prompt_share) * GPT4O_PRICE[1]
    return B_TOKEN * per_token / 1e6 * 1000


def collect() -> Dict[str, dict]:
    """Per model: greedy run, 3-seed search runs, and the question ids every run completed."""
    data = {
        "qwen2.5:7b": {"greedy": [load("extra/greedy")]},
        "qwen2.5:32b": {"greedy": [load("qwen32b/greedy")]},
    }
    for method, stem in SEARCH.items():
        data["qwen2.5:7b"][method] = [load(f"v2_test/{stem}_cap20000_s{s}") for s in range(3)]
        data["qwen2.5:32b"][method] = [load(f"qwen32b/{stem}_cap20000_s{s}") for s in range(3)]
    data["qwen2.5:7b"]["lats"] = [load("test/lats_K5_N3_s0")]
    for model, runs in data.items():
        ids = None
        for group in runs.values():
            for run in group:
                ids = set(run) if ids is None else ids & set(run)
        runs["ids"] = sorted(ids)
    return data


def main_table(data: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    print("== Main table (EM mean, sample std over seeds; delta vs greedy with paired bootstrap 95% CI)")
    for model, runs in data.items():
        ids = runs["ids"]
        low, high = PRICES[model]
        greedy = correct(runs["greedy"][0], ids)
        print(f"-- {model}: n = {len(ids)} questions")
        for method in ("greedy", "beam", "mcts", "phs", "lats"):
            if method not in runs:
                continue
            group = runs[method]
            per_seed = [100 * correct(r, ids).mean() for r in group]
            mean_q = np.mean([correct(r, ids) for r in group], axis=0)
            row = {
                "em": float(np.mean(per_seed)),
                "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                "seeds": [round(float(x), 1) for x in per_seed],
                "tokens": float(np.mean([r[t]["C_q"] for r in group for t in ids])),
                "calls": float(np.mean([r[t]["n_llm_calls"] for r in group for t in ids])),
                "max_cq": max(r[t]["C_q"] for r in group for t in ids),
                "usd_low": usd_per_1k(group, ids, low),
                "usd_high": usd_per_1k(group, ids, high),
                "prompt_share": float(
                    sum(r[t]["prompt_tokens"] for r in group for t in ids)
                    / sum(r[t]["C_q"] for r in group for t in ids)
                ),
                "forced": 100 * float(np.mean([r[t]["forced_finish"] for r in group for t in ids])),
                "unanswered": 100 * float(np.mean([r[t]["aborted"] for r in group for t in ids])),
                "any_seed": 100 * float(np.mean(np.max([correct(r, ids) for r in group], axis=0))),
            }
            if method != "greedy":
                d = 100 * (mean_q - greedy)
                lo, hi = boot_ci(d)
                row.update(delta=float(d.mean()), ci=(float(lo), float(hi)))
            out[f"{model}/{method}"] = row
            delta = f"  delta {row['delta']:+.1f} [{row['ci'][0]:+.1f}, {row['ci'][1]:+.1f}]" if "delta" in row else ""
            std = f" +- {row['std']:.1f}" if row["std"] is not None else ""
            print(
                f"{LABEL[method]:7s} EM {row['em']:.1f}{std} {row['seeds']}{delta}  tokens {row['tokens']:.0f} "
                f"(max {row['max_cq']})  calls {row['calls']:.1f}  $/1k {row['usd_low']:.2f}-{row['usd_high']:.2f}  "
                f"prompt share {row['prompt_share']:.3f}  forced {row['forced']:.0f}%  unanswered {row['unanswered']:.0f}%  "
                f"any-seed {row['any_seed']:.1f}"
            )
    return out


def extras(data: Dict[str, dict], table: Dict[str, dict]) -> None:
    print("\n== GPT-4o cost per 1k questions")
    print(f"assumed {GPT4O_PROMPT_SHARE:.0%} prompt share: {gpt4o_usd_per_1k():.2f};  all tokens priced as input (lower bound): {gpt4o_usd_per_1k(1.0):.2f}")
    for key in ("qwen2.5:32b/beam", "qwen2.5:32b/mcts", "qwen2.5:7b/beam"):
        tok = table[key]["tokens"]
        print(f"break-even flat price for {key}: {gpt4o_usd_per_1k() / tok * 1000:.2f} $/M "
              f"(lower bound {gpt4o_usd_per_1k(1.0) / tok * 1000:.2f})")

    print("\n== 32B minus 7B, same method (paired bootstrap)")
    ids = data["qwen2.5:32b"]["ids"]
    for method in ("greedy", "beam", "mcts", "phs"):
        big = np.mean([correct(r, ids) for r in data["qwen2.5:32b"][method]], axis=0)
        small = np.mean([correct(r, ids) for r in data["qwen2.5:7b"][method]], axis=0)
        d = 100 * (big - small)
        lo, hi = boot_ci(d)
        print(f"{LABEL[method]:7s} {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")

    print("\n== EM by question type (bridge / comparison)")
    for model, runs in data.items():
        ids = runs["ids"]
        kinds = {t: runs["greedy"][0][t]["type"] for t in ids}
        for method in ("greedy", "beam"):
            parts = []
            for kind in ("bridge", "comparison"):
                sub = [t for t in ids if kinds[t] == kind]
                parts.append(f"{kind} {100 * np.mean([correct(r, sub).mean() for r in runs[method]]):.1f} (n={len(sub)})")
            print(f"{model} {LABEL[method]:7s} " + "  ".join(parts))

    print("\n== Repeatability: identical 7B beam config run twice (seed 0, 20k hard cap)")
    a, b = load("v2_test/beam_K3_W1_cap20000_s0"), load("budget_hard/beam_K3_hardcap20000")
    same = sum((a[t]["final_answer"] or "") == (b[t]["final_answer"] or "") for t in a)
    print(f"EM {100 * correct(a, list(a)).mean():.1f} vs {100 * correct(b, list(a)).mean():.1f}; same answer on {same}/{len(a)}")

    print("\n== LATS tokens by kind (mean per question)")
    lats = data["qwen2.5:7b"]["lats"][0]
    kinds = sorted({k for r in lats.values() for k in r["tokens_by_kind"]})
    print({k: round(float(np.mean([r["tokens_by_kind"].get(k, 0) for r in lats.values()]))) for k in kinds})

    print("\n== 7B ablations at the 7,533-token soft cap (test split, seed 0): EM, mean C(q)")
    ref = correct(load("extra/greedy"), sorted(load("extra/greedy")))
    ids = sorted(load("extra/greedy"))
    rows = {
        "beam K2": "extra/beam_K2_W1_gate", "beam K3": "test/beam_K3_W1_gate_s0", "beam K5": "extra/beam_K5_W1_gate",
        "mcts K2": "extra/mcts_K2_N3_gate", "mcts K3": "test/mcts_K3_N3_gate_s0", "mcts K5": "extra/mcts_K5_N3_gate",
        "phs K2": "extra/phs_K2_gate", "phs K3": "test/phs_K3_gate_s0", "phs K5": "extra/phs_K5_gate",
        "mcts K3 N5": "extra/mcts_K3_N5_gate",
        "beam K3 random": "extra/beam_K3_W1_gate_random", "beam K3 heuristic": "extra/beam_K3_W1_gate_heuristic",
        "lats K5 N3": "test/lats_K5_N3_s0",
    }
    runs = {name: load(base) for name, base in rows.items()}
    for name, run in runs.items():
        x = correct(run, ids)
        lo, hi = boot_ci(100 * (x - ref))
        print(f"{name:18s} EM {100 * x.mean():.1f}  C(q) {np.mean([run[t]['C_q'] for t in ids]):.0f}  "
              f"forced {100 * np.mean([run[t]['forced_finish'] for t in ids]):.0f}%  "
              f"minus greedy {100 * (x - ref).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    for method in ("beam", "mcts", "phs"):
        d = 100 * (correct(runs[f"{method} K5"], ids) - correct(runs[f"{method} K2"], ids))
        lo, hi = boot_ci(d)
        print(f"{method} K5 minus K2: {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    pooled = 100 * np.mean([correct(runs[f"{m} K5"], ids) - correct(runs[f"{m} K2"], ids) for m in ("beam", "mcts", "phs")], axis=0)
    lo, hi = boot_ci(pooled)
    print(f"K5 minus K2, mean over the three methods: {pooled.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    for other in ("random", "heuristic"):
        d = 100 * (correct(runs["beam K3"], ids) - correct(runs[f"beam K3 {other}"], ids))
        lo, hi = boot_ci(d)
        print(f"beam K3 V_theta minus {other}: {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")

    print("\n== Method fixes (loop pruning + finish branching + answer vote), beam K3, seed 0, soft caps")
    for split, base, caps in (("tuning split, n=150", "v2_ablation", (20000,)), ("test split, n=300", "budget_sweep", (2511, 5000, 10000, 20000))):
        import csv
        with open(RES / base / "summary.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                print(f"{split}: cap {r['cap']:>6s} fixes {r['fixes']:22s} EM {r['EM']} C(q) {r['mean C(q)']}")


def mechanism(data: Dict[str, dict]) -> None:
    """Where the search gain comes from, and how well V_theta ranks the answers found in a tree."""
    from sklearn.metrics import roc_auc_score

    from agent.rollout_runner import compute_exact_match

    print("\n== Where the gain comes from (20k hard cap, 3 seeds)")
    for model, runs in data.items():
        ids = runs["ids"]
        greedy = runs["greedy"][0]
        unanswered = [t for t in ids if greedy[t]["aborted"]]
        answered = [t for t in ids if not greedy[t]["aborted"]]
        capped = sum(greedy[t]["stop_reason"] == "budget" for t in ids)
        print(f"-- {model}: greedy unanswered on {len(unanswered)}/{len(ids)}; greedy reached its 7,533-token soft cap on {capped}")
        for method in SEARCH:
            group = runs[method]
            mean_q = {t: float(np.mean([r[t]["is_correct"] for r in group])) for t in ids}
            from_unanswered = 100 * sum(mean_q[t] for t in unanswered) / len(ids)
            from_answered = 100 * sum(mean_q[t] - greedy[t]["is_correct"] for t in answered) / len(ids)
            forced = [r[t]["is_correct"] for r in group for t in ids if r[t]["forced_finish"]]
            n_finished, labels, values = [], [], []
            for r in group:
                for t in ids:
                    done = [e for e in r[t]["value_log"]
                            if e.get("final_answer") is not None and not e.get("pruned") and not e.get("forced_finish")]
                    n_finished.append(len(done))
                    labels += [int(bool(compute_exact_match(e["final_answer"], r[t]["ground_truth"]))) for e in done]
                    values += [e["value"] for e in done]
            n_finished = np.array(n_finished)
            print(
                f"{LABEL[method]:5s} gain from greedy-unanswered {from_unanswered:+.1f}, from greedy-answered {from_answered:+.1f}; "
                f"forced-finish EM {100 * np.mean(forced):.1f} (n={len(forced)}); finished answers per tree {n_finished.mean():.2f}, "
                f"trees with >=2: {100 * (n_finished >= 2).mean():.0f}%; V_theta AUC on finished nodes {roc_auc_score(labels, values):.2f}"
            )


def checks(data: Dict[str, dict], table: Dict[str, dict]) -> None:
    """Checks on the comparison itself: cap mismatch, forced finishes, GPT-4o interval, LATS at equal cap."""
    rng = np.random.default_rng(1)

    print("\n== Proposal criterion: mean C(q) <= B_token")
    for key, row in table.items():
        print(f"{key}: mean C(q) {row['tokens']:.0f} -> {'meets' if row['tokens'] <= B_TOKEN else 'exceeds'} B_token = {B_TOKEN}")

    print("\n== Search vs greedy by how greedy stopped (greedy: 7,533 soft cap; search: 20k hard cap)")
    names = {"finished": "answered", "exhausted": "8 steps, no answer", "budget": "hit 7,533 cap"}
    for model, runs in data.items():
        ids = runs["ids"]
        greedy = runs["greedy"][0]
        print(f"-- {model}")
        for method in ("beam", "mcts"):
            group = runs[method]
            mean_q = {t: float(np.mean([r[t]["is_correct"] for r in group])) for t in ids}
            for reason, label in names.items():
                sub = [t for t in ids if greedy[t]["stop_reason"] == reason]
                g = 100 * np.mean([greedy[t]["is_correct"] for t in sub])
                s_em = 100 * np.mean([mean_q[t] for t in sub])
                contrib = 100 * sum(mean_q[t] - greedy[t]["is_correct"] for t in sub) / len(ids)
                print(f"{LABEL[method]:5s} greedy {label:19s} n={len(sub):3d}: greedy EM {g:5.1f}, search EM {s_em:5.1f}, "
                      f"contribution to gain {contrib:+.1f}")
            keep = [t for t in ids if greedy[t]["stop_reason"] != "budget"]
            d = 100 * np.array([mean_q[t] - greedy[t]["is_correct"] for t in keep])
            lo, hi = boot_ci(d)
            print(f"{LABEL[method]:5s} gain excluding questions where greedy hit its cap (n={len(keep)}): {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")

    print("\n== Forced finishes in search runs")
    for model, runs in data.items():
        ids = runs["ids"]
        for method in SEARCH:
            rows = [r[t] for r in runs[method] for t in ids]
            correct_rows = [r for r in rows if r["is_correct"]]
            forced = [r for r in rows if r["forced_finish"]]
            print(f"{model} {LABEL[method]:5s} forced {100 * len(forced) / len(rows):.0f}% of questions, EM on those {100 * np.mean([r['is_correct'] for r in forced]):.1f}; "
                  f"{100 * np.mean([r['forced_finish'] for r in correct_rows]):.1f}% of correct answers are forced; "
                  f"points of EM from forced finishes {100 * sum(r['is_correct'] for r in forced) / len(rows):.1f}")

    print("\n== EM by greedy trajectory length (steps)")
    bins = (("1-3", 1, 3), ("4-5", 4, 5), ("6-8", 6, 8))
    for model, runs in data.items():
        ids = runs["ids"]
        greedy = runs["greedy"][0]
        # A forced finish() adds one node to the path; it is not one of the agent's own steps.
        steps = {t: greedy[t]["depth"] - int(greedy[t]["forced_finish"] and greedy[t]["final_answer"] is not None)
                 for t in ids}
        for name, lo_d, hi_d in bins:
            sub = [t for t in ids if lo_d <= steps[t] <= hi_d]
            parts = [f"greedy {100 * np.mean([greedy[t]['is_correct'] for t in sub]):.1f}"]
            for method in ("beam", "mcts"):
                parts.append(f"{method} {100 * np.mean([r[t]['is_correct'] for r in runs[method] for t in sub]):.1f}")
            print(f"{model} greedy steps {name} (n={len(sub)}): " + ", ".join(parts))

    print("\n== Distinct children per branched expansion (K = 3)")
    for model, runs in data.items():
        for method in SEARCH:
            drawn, distinct = [], []
            for r in runs[method]:
                for t in runs["ids"]:
                    by_parent: Dict[int, list] = {}
                    for e in r[t]["value_log"]:
                        if e.get("branched"):
                            by_parent.setdefault(e["parent_id"], []).append(e.get("n_samples", 1))
                    for members in by_parent.values():
                        drawn.append(sum(members))
                        distinct.append(len(members))
            print(f"{model} {LABEL[method]:5s} samples drawn {np.mean(drawn):.2f}, distinct actions {np.mean(distinct):.2f}, "
                  f"all distinct in {100 * np.mean(np.array(distinct) == np.array(drawn)):.0f}% of branched expansions")

    print("\n== Search behaviour (20k hard cap, 3 seeds)")
    for model, runs in data.items():
        for method in SEARCH:
            rows = [r[t] for r in runs[method] for t in runs["ids"]]
            # The root always branches; the gate only applies to the other expansions.
            gated = sum(r["n_branched"] - 1 for r in rows) / sum(r["n_expansions"] - 1 for r in rows)
            print(f"{model} {LABEL[method]:5s} expansions with K candidates {100 * sum(r['n_branched'] for r in rows) / sum(r['n_expansions'] for r in rows):.0f}% "
                  f"(non-root {100 * gated:.0f}%), tokens on pruned branches {100 * sum(r['pruned_tokens'] for r in rows) / sum(r['C_q'] for r in rows):.0f}%, "
                  f"backtracks per question {np.mean([r['n_backtracks'] for r in rows]):.2f}, "
                  f"questions with a backtrack {100 * np.mean([r['n_backtracks'] > 0 for r in rows]):.0f}%")

    print("\n== Search minus GPT-4o greedy (unpaired: only GPT-4o's total is available)")
    gpt = 100 * rng.binomial(GPT4O_N, GPT4O_CORRECT / GPT4O_N, 10000) / GPT4O_N
    print(f"GPT-4o {100 * GPT4O_CORRECT / GPT4O_N:.1f}%, 95% interval [{np.percentile(gpt, 2.5):.1f}, {np.percentile(gpt, 97.5):.1f}]")
    for model, runs in data.items():
        ids = runs["ids"]
        for method in ("greedy", "beam", "mcts", "phs"):
            mean_q = np.mean([correct(r, ids) for r in runs[method]], axis=0)
            idx = rng.integers(0, len(ids), (10000, len(ids)))
            d = 100 * mean_q[idx].mean(axis=1) - gpt
            print(f"{model} {LABEL[method]:6s} minus GPT-4o: {100 * mean_q.mean() - 100 * GPT4O_CORRECT / GPT4O_N:+.1f} "
                  f"[{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]")

    print("\n== LATS vs V_theta search at the same 7,533-token soft cap (7B, paired)")
    lats = load("test/lats_K5_N3_s0")
    ids = sorted(lats)
    for name, bases in (("MCTS K5 N3 (seed 0)", ["extra/mcts_K5_N3_gate"]),
                        ("MCTS K3 N3 (3 seeds)", [f"test/mcts_K3_N3_gate_s{s}" for s in range(3)]),
                        ("Beam K3 (3 seeds)", [f"test/beam_K3_W1_gate_s{s}" for s in range(3)])):
        group = [load(b) for b in bases]
        mean_q = np.mean([correct(r, ids) for r in group], axis=0)
        d = 100 * (mean_q - correct(lats, ids))
        lo, hi = boot_ci(d)
        tok = np.mean([r[t]["C_q"] for r in group for t in ids])
        print(f"{name}: EM {100 * mean_q.mean():.1f}, tokens {tok:.0f}; minus LATS {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"LATS: EM {100 * correct(lats, ids).mean():.1f}, tokens {np.mean([lats[t]['C_q'] for t in ids]):.0f}, "
          f"forced {100 * np.mean([lats[t]['forced_finish'] for t in ids]):.0f}%")

    print("\n== 7B beam at the same 7,533 soft cap as greedy (3 seeds, paired)")
    greedy = data["qwen2.5:7b"]["greedy"][0]
    ids = data["qwen2.5:7b"]["ids"]
    for stem in ("beam_K3_W1_gate", "mcts_K3_N3_gate", "phs_K3_gate"):
        group = [load(f"test/{stem}_s{s}") for s in range(3)]
        per_seed = [100 * correct(r, ids).mean() for r in group]
        d = 100 * (np.mean([correct(r, ids) for r in group], axis=0) - correct(greedy, ids))
        lo, hi = boot_ci(d)
        print(f"{stem}: EM {np.mean(per_seed):.1f} +- {np.std(per_seed, ddof=1):.1f}, tokens {np.mean([r[t]['C_q'] for r in group for t in ids]):.0f}; "
              f"minus greedy {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")


def sampling_checks() -> None:
    """How peaked the policy is, and how often K samples coincide (pilot runs on validation[:20])."""
    import math

    path = ROOT / "val_rollouts.jsonl"
    if path.exists():
        steps = [s for line in open(path, encoding="utf-8") if line.strip() for s in json.loads(line)["steps"]
                 if s["info"].get("completion_tokens")]
        joint = np.array([math.exp(s["info"]["action_logprob"]) for s in steps])
        per_token = np.array([math.exp(s["info"]["action_logprob"] / s["info"]["completion_tokens"]) for s in steps])
        print(f"\n== 7B greedy steps (Track A val rollouts, n={len(steps)}): probability of the whole greedy completion "
              f"median {np.median(joint):.2f}; per-token geometric mean median {np.median(per_token):.2f}")
    print("\n== Pilot (20 questions, beam K = 3, 7B): distinct actions among 3 samples")
    for name, base in (("i.i.d. T=0.7", "smoke_v1/beam_heuristic"), ("diverse", "smoke/beam_heuristic")):
        counts = []
        for r in load(base).values():
            by_parent: Dict[int, list] = {}
            for e in r["value_log"]:
                by_parent.setdefault(e["parent_id"], []).append(e.get("n_samples", 1))
            counts += [len(m) for m in by_parent.values() if sum(m) == 3]
        counts = np.array(counts)
        print(f"{name}: {len(counts)} expansions, mean distinct {counts.mean():.2f}, all identical {100 * (counts == 1).mean():.0f}%, "
              f"all distinct {100 * (counts == 3).mean():.0f}%")


def budget_curve() -> Dict[str, list]:
    print("\n== 7B hard-cap budget curve (seed 0)")
    out = {"beam": [], "greedy": []}
    for method, caps in (("beam", (2511, 5000, 10000, 20000, 40000)), ("greedy", (2511, 5000))):
        for cap in caps:
            run = load(f"budget_hard/{'beam_K3' if method == 'beam' else 'greedy'}_hardcap{cap}")
            x = np.array([float(r["is_correct"]) for r in run.values()])
            lo, hi = boot_ci(100 * x)
            row = (cap, 100 * x.mean(), lo, hi, float(np.mean([r["C_q"] for r in run.values()])),
                   max(r["C_q"] for r in run.values()))
            out[method].append(row)
            print(f"{method:6s} cap {cap:6d}: EM {row[1]:.1f} [{lo:.1f}, {hi:.1f}]  mean C(q) {row[4]:.0f}  max C(q) {row[5]}")
    for cap in (2511, 5000):
        beam, greedy = load(f"budget_hard/beam_K3_hardcap{cap}"), load(f"budget_hard/greedy_hardcap{cap}")
        ids = sorted(set(beam) & set(greedy))
        diff = 100 * (correct(beam, ids) - correct(greedy, ids))
        lo, hi = boot_ci(diff)
        print(f"beam minus greedy at hard cap {cap} (paired, n={len(ids)}): {diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    return out


def figure(table: Dict[str, dict], curve: Dict[str, list]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"qwen2.5:7b": "#1f77b4", "qwen2.5:32b": "#d95f02"}
    markers = {"greedy": "o", "beam": "s", "mcts": "^", "phs": "D", "lats": "X"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.55), gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) accuracy vs dollar cost; each bar spans the low and high hosted price
    for key, row in table.items():
        model, method = key.split("/")
        if method == "lats":  # run at the 7,533-token soft cap, so it is reported with the ablations instead
            continue
        c = colors[model]
        ax.plot([row["usd_low"], row["usd_high"]], [row["em"]] * 2, color=c, lw=1.0, alpha=0.55, marker="|", ms=4,
                solid_capstyle="butt")
        mid = float(np.sqrt(row["usd_low"] * row["usd_high"]))
        ax.errorbar(mid, row["em"], yerr=row["std"] or 0, fmt=markers[method], color=c, ms=4.5, capsize=2, lw=0.8,
                    markeredgecolor="white", markeredgewidth=0.4)
    gpt = gpt4o_usd_per_1k()
    ax.axhline(GPT4O_EM, color="0.6", lw=0.5, ls=":", zorder=0)
    ax.plot(gpt, GPT4O_EM, marker="*", color="k", ms=9, ls="none", zorder=5)
    ax.annotate("GPT-4o greedy", (gpt, GPT4O_EM), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(0.12, 12)
    ax.set_ylim(30, 57)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Estimated cost (USD per 1,000 questions)")
    ax.set_ylabel("Exact match (%)")
    ax.set_title("(a) Accuracy vs. dollar cost", fontsize=8)
    handles = [Line2D([], [], marker=markers[m], color="0.35", ls="none", ms=4.5, label=LABEL[m])
               for m in markers if m != "lats"]
    handles += [Line2D([], [], color=colors["qwen2.5:7b"], lw=1.5, label="Qwen2.5-7B"),
                Line2D([], [], color=colors["qwen2.5:32b"], lw=1.5, label="Qwen2.5-32B")]
    ax.legend(handles=handles, ncol=3, fontsize=6.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.47),
              columnspacing=1.2, handletextpad=0.4)

    # (b) 7B accuracy vs hard per-question token cap
    for method, color, marker in (("beam", colors["qwen2.5:7b"], "s"), ("greedy", "0.35", "o")):
        rows = curve[method]
        caps = [r[0] * (1.0 if method == "beam" else 1.04) for r in rows]  # small offset so error bars do not overlap
        em = np.array([r[1] for r in rows])
        err = [em - np.array([r[2] for r in rows]), np.array([r[3] for r in rows]) - em]
        bx.errorbar(caps, em, yerr=err, fmt=f"-{marker}", color=color, ms=4, capsize=2, lw=1,
                    label=f"{LABEL[method]} (hard cap)")
    bx.axhline(table["qwen2.5:7b/greedy"]["em"], color="0.35", lw=0.8, ls="--", label="Greedy (7.5k soft cap)")
    bx.axvline(B_TOKEN, color="k", lw=0.5, ls=":")
    bx.annotate(r"$B_{\mathrm{token}}$", (B_TOKEN, 43.5), xytext=(3, 0), textcoords="offset points", fontsize=7)
    bx.set_xscale("log")
    bx.set_xticks([2511, 5000, 10000, 20000, 40000])
    bx.set_xticklabels(["2.5k", "5k", "10k", "20k", "40k"])
    bx.minorticks_off()
    bx.set_ylim(12, 46)
    bx.set_xlabel("Hard cap on $C(q)$ (tokens per question)")
    bx.set_ylabel("Exact match (%)")
    bx.set_title("(b) Qwen2.5-7B under a token cap", fontsize=8)
    bx.legend(fontsize=6.5, frameon=False, loc="lower right")

    fig.tight_layout(pad=0.4, w_pad=1.2)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "cost_accuracy.pdf")
    fig.savefig(FIG / "cost_accuracy.png", dpi=200)
    print(f"\nWrote {FIG / 'cost_accuracy.pdf'}")


def main() -> None:
    data = collect()
    table = main_table(data)
    extras(data, table)
    mechanism(data)
    checks(data, table)
    sampling_checks()
    curve = budget_curve()
    figure(table, curve)


if __name__ == "__main__":
    main()
