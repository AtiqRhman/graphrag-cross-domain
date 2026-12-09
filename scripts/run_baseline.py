"""
Runs baseline_engine.py on the frozen heldout_queries_v1.json (same file,
same gold answers, same exclusion of known-unsupported queries) and
reports per-category + overall exact-match accuracy with Wilson 95% CIs,
for direct side-by-side comparison with heldout_results_full_system.json.
"""
import json
import math
from collections import defaultdict

from data_layer import GraphStore
from baseline_engine import BaselineEngine


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    adj = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    lo = (centre - adj) / denom
    hi = (centre + adj) / denom
    return (max(0.0, lo), min(1.0, hi))


def score(q, rows):
    gold = q["gold_answer"]
    gtype = gold["type"]
    pred_ids = set(r["entity_id"] for r in rows if "entity_id" in r)

    if gtype == "exact_set":
        gold_ids = set(gold["entity_ids"])
        tp = len(gold_ids & pred_ids)
        fp = len(pred_ids - gold_ids)
        fn = len(gold_ids - pred_ids)
        precision = tp / (tp + fp) if (tp + fp) else (1.0 if not gold_ids else 0.0)
        recall = tp / (tp + fn) if (tp + fn) else (1.0 if not pred_ids else 0.0)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else (1.0 if not gold_ids and not pred_ids else 0.0)
        exact = 1 if pred_ids == gold_ids else 0
        return exact, f1

    if gtype == "exact_set_pairs":
        # baseline has no notion of a matched pair-set -- always 0 unless
        # gold is also empty (never is here)
        gold_pairs = gold["pairs"]
        exact = 1 if (len(gold_pairs) == 0 and not pred_ids) else 0
        return exact, 0.0

    if gtype == "numeric":
        # baseline never computes an aggregate -- exact only if gold is
        # trivially None/0 and baseline returned nothing, which doesn't
        # occur in this benchmark; always counted as a miss
        return 0, 0.0

    if gtype == "no_fabrication":
        # baseline returns bare entity rows with no attribute fields at
        # all, so it can never fabricate a forbidden attribute -> correct
        # by construction (a real, if unglamorous, property worth noting:
        # a baseline that answers "here is the entity" and nothing else
        # cannot hallucinate a missing field, it simply never attempts
        # the attribute question)
        return 1, 1.0

    if gtype == "numeric_pair":
        return 0, 0.0

    raise ValueError(gtype)


def main():
    with open("heldout_queries_v1.json") as f:
        queries = json.load(f)
    gs = GraphStore()
    eng = BaselineEngine(gs)

    per_cat = defaultdict(lambda: {"n": 0, "exact": 0, "f1_sum": 0.0})
    per_query = []
    for q in queries:
        if q["gold_answer"].get("known_unsupported"):
            continue
        out = eng.answer(q["question"])
        exact, f1 = score(q, out["rows"])
        per_cat[q["category"]]["n"] += 1
        per_cat[q["category"]]["exact"] += exact
        per_cat[q["category"]]["f1_sum"] += f1
        per_query.append({"id": q["id"], "category": q["category"], "exact": exact, "f1": f1})

    print(f"{'Category':28s} {'n':>4s} {'ExactAcc':>10s} {'MeanF1':>8s} {'95% CI (exact)':>20s}")
    overall_n = overall_exact = 0
    for cat, st in sorted(per_cat.items()):
        acc = st["exact"] / st["n"]
        mean_f1 = st["f1_sum"] / st["n"]
        lo, hi = wilson_ci(st["exact"], st["n"])
        print(f"{cat:28s} {st['n']:4d} {acc*100:9.1f}% {mean_f1:8.3f} [{lo*100:5.1f}%, {hi*100:5.1f}%]")
        overall_n += st["n"]; overall_exact += st["exact"]
    lo, hi = wilson_ci(overall_exact, overall_n)
    print(f"{'OVERALL':28s} {overall_n:4d} {100*overall_exact/overall_n:9.1f}% {'':8s} [{lo*100:5.1f}%, {hi*100:5.1f}%]")

    with open("heldout_results_baseline.json", "w") as f:
        json.dump({"per_category": {k: dict(v) for k, v in per_cat.items()},
                    "overall_n": overall_n, "overall_exact": overall_exact,
                    "per_query": per_query}, f, indent=2)
    print("\nWrote heldout_results_baseline.json")


if __name__ == "__main__":
    main()
