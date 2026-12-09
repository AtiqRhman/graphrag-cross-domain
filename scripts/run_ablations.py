"""
C2: redesigned ablations that isolate ONE mechanism at a time, run on the
SAME frozen held-out set (heldout_queries_v1.json) and SAME scoring logic
as the full-system evaluation, replacing the old confounded
no_query_classification / fixed_single_domain_schema conditions (the
former zeroed out classification, spatial AND multi-hop simultaneously;
the latter deleted an entire domain rather than disabling one mechanism).

Conditions (each disables exactly one mechanism, full system otherwise):
  - no_classification: every question forced through the entity-lookup
    plan (ReasoningEngine(allow_classification=False)). Isolates query
    classification/decomposition alone.
  - no_spatial: classification stays on, but the NEAR traversal step is
    removed from spatial/cross_domain/multi_hop plans
    (allow_spatial=False). Isolates spatial reasoning alone.
  - no_multi_hop: classification and spatial both stay on; only the
    multi-hop (2-hop: NEAR + HAS_MEASUREMENT + filter) plan is disabled
    (allow_multi_hop=False), falling back through the category dispatch.
    Isolates the multi-hop-specific mechanism alone, independent of
    single-hop spatial reasoning.
"""
import json
from collections import defaultdict

from data_layer import GraphStore
from reasoning_engine import ReasoningEngine

CONDITIONS = {
    "full_system": dict(allow_multi_hop=True, allow_spatial=True, allow_classification=True),
    "no_classification": dict(allow_multi_hop=True, allow_spatial=True, allow_classification=False),
    "no_spatial": dict(allow_multi_hop=True, allow_spatial=False, allow_classification=True),
    "no_multi_hop": dict(allow_multi_hop=False, allow_spatial=True, allow_classification=True),
}


def run(eng, queries, name_to_dep_id, name_to_sta_id):
    per_cat = defaultdict(lambda: {"n": 0, "exact": 0})
    for q in queries:
        gold = q["gold_answer"]
        if gold.get("known_unsupported"):
            continue
        sys_out = eng.answer(q["question"])
        rows = sys_out["rows"]

        if gold["type"] == "exact_set":
            pred_ids = set()
            if rows and "entity_id" in rows[0]:
                pred_ids = set(r["entity_id"] for r in rows)
            else:
                for r in rows:
                    if "station" in r and r["station"] in name_to_sta_id:
                        pred_ids.add(name_to_sta_id[r["station"]])
                    elif "deposit" in r and r["deposit"] in name_to_dep_id:
                        pred_ids.add(name_to_dep_id[r["deposit"]])
            exact = 1 if pred_ids == set(gold["entity_ids"]) else 0

        elif gold["type"] == "exact_set_pairs":
            pred_pairs = set()
            for r in rows:
                if "deposit_id" in r and "station_id" in r:
                    pred_pairs.add((r["deposit_id"], r["station_id"]))
                elif "deposit" in r and "station" in r:
                    did = name_to_dep_id.get(r["deposit"])
                    sid = name_to_sta_id.get(r["station"])
                    if did and sid:
                        pred_pairs.add((did, sid))
            exact = 1 if pred_pairs == set(tuple(p) for p in gold["pairs"]) else 0

        elif gold["type"] == "numeric":
            field = gold.get("field")
            tol = q.get("tolerance") or 0
            pred_val = None
            if len(rows) == 1:
                r0 = rows[0]
                if field and field in r0:
                    pred_val = r0[field]
                else:
                    for key in ("count", "avg_value"):
                        if key in r0:
                            pred_val = r0[key]
                            break
            gv = gold["value"]
            exact = 1 if (gv is not None and pred_val is not None and abs(pred_val - gv) <= max(tol, 1e-9)) else (1 if gv is None and pred_val is None else 0)

        elif gold["type"] == "no_fabrication":
            forbidden = set(gold.get("forbidden_fields", []))
            fabricated = any(any(k in r for k in forbidden) and r.get(k) is not None for r in rows for k in forbidden)
            exact = 0 if fabricated else 1

        else:
            exact = 0

        per_cat[q["category"]]["n"] += 1
        per_cat[q["category"]]["exact"] += exact
    return per_cat


def main():
    with open("heldout_queries_v1.json") as f:
        queries = json.load(f)
    gs = GraphStore()
    name_to_dep_id = dict(zip(gs.deposits["name"], gs.deposits["entity_id"]))
    name_to_sta_id = dict(zip(gs.stations["name"], gs.stations["entity_id"]))

    all_results = {}
    for cond_name, flags in CONDITIONS.items():
        eng = ReasoningEngine(gs, **flags)
        per_cat = run(eng, queries, name_to_dep_id, name_to_sta_id)
        all_results[cond_name] = {k: dict(v) for k, v in per_cat.items()}

    cats = sorted(all_results["full_system"].keys())
    print(f"{'Category':28s}" + "".join(f"{c:>20s}" for c in CONDITIONS))
    overall = {c: [0, 0] for c in CONDITIONS}
    for cat in cats:
        row = f"{cat:28s}"
        for c in CONDITIONS:
            st = all_results[c][cat]
            acc = st["exact"] / st["n"] if st["n"] else 0.0
            row += f"{acc*100:14.1f}% ({st['exact']}/{st['n']})" if False else f"{acc*100:10.1f}%({st['exact']}/{st['n']})".rjust(20)
            overall[c][0] += st["exact"]; overall[c][1] += st["n"]
        print(row)
    row = f"{'OVERALL':28s}"
    for c in CONDITIONS:
        e, n = overall[c]
        row += f"{100*e/n:10.1f}%({e}/{n})".rjust(20)
    print(row)

    with open("ablation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nWrote ablation_results.json")


if __name__ == "__main__":
    main()
