"""
Scores the full v2 held-out set (122 queries: the frozen 59 from v1 plus
63 new naturalistic/adversarial queries) against the reasoning engine,
extending score_query() from scorer.py with two new gold types:
  - "compound": a question with two independent sub-answers; scored as
    partial credit (0.5 per correctly-addressed part) since the engine
    can only route to one category/plan per question by design.
  - "numeric" with value=None: correct behavior is NOT returning a
    fabricated number (same no-fabrication spirit as missing-attribute
    queries, reused here for the "tally" aggregation-synonym case).
Also classifies every non-known-gap failure into an error-taxonomy
bucket for the A3 writeup, rather than leaving failures unclassified.
"""
import json
import re
from collections import defaultdict, Counter

from data_layer import GraphStore
from reasoning_engine import ReasoningEngine, QueryClassifier

_classifier = QueryClassifier()

# See scorer.py for the full rationale.
# A missing-attribute ("no_fabrication") response must resolve the exact
# entity named in the question, not merely avoid inventing a number for a
# forbidden field (which zero rows / a wrong entity would also satisfy).
_ENTITY_NAME_RE = re.compile(r"(?:deposit|water station|station)\s+(.+?)\s*\?\s*$", re.IGNORECASE)


def _expected_entity_name(question):
    m = _ENTITY_NAME_RE.search(question)
    return m.group(1).strip() if m else None


def classify_failure(q, sys_out, exact):
    """A3 error taxonomy: bucket every failure by root cause. Where a bug
    has since been fixed (comparator synonyms, superlative phrasing, basic
    typo tolerance), this checks the engine's ACTUAL current behavior
    rather than trusting the query's `note` field, which was written at
    construction time, before those fixes existed, and would otherwise
    misreport an already-fixed case under its old bucket."""
    if exact:
        return None
    note = q.get("note", "")
    expected_spatial = q["category"] in ("spatial", "spatial_naturalistic", "multi_hop",
                                          "cross_domain", "cross_domain_filtering",
                                          "cross_domain_filtering_naturalistic")
    if expected_spatial and sys_out.get("category") == "comparison":
        return "misclassified-to-comparison (distance phrase 'less than/no more than Nkm' collides with COMPARISON_WORDS)"
    # Name-collision check runs early and is checked against the engine's
    # ACTUAL rows (ground truth), ahead of any note-based heuristic below:
    # a note written at construction time (e.g. "typo"/"transposition")
    # can no longer be trusted to name the root cause once a fix (fuzzy
    # matching, comparator synonyms) changes what the engine actually
    # returns. If the engine's own rows contain two or more entries
    # sharing an exact name (whether under "name", "station", or
    # "deposit"), that is a real name collision regardless of why the
    # query originally failed to resolve, and is scored as such rather
    # than under a stale bucket.
    rows = sys_out.get("rows", [])
    gtype = q["gold_answer"]["type"]
    if gtype in ("exact_set", "exact_set_pairs") and rows:
        # Rows carry stable deposit_id/station_id, so two rows sharing a
        # NAME are only a genuine, unresolved name-collision failure if
        # they ALSO differ in id -- same name + same id is just the same
        # entity appearing once, not a collision.
        for key, id_key in (("name", "entity_id"), ("station", "station_id"), ("deposit", "deposit_id")):
            names = [r[key] for r in rows if key in r]
            if len(names) != len(set(names)):
                ids = [r.get(id_key) for r in rows if key in r]
                if len(set(ids)) > 1 or any(i is None for i in ids):
                    return "name-collision / top-N-limit (disclosed, Section sec:evaldesign)"
    if "extract_distance_km" in note or "10km default" in note or ("within" in note and "pattern" in note):
        return "distance-phrase-not-recognized (parser falls back to 10km default)"
    if ("comparator" in note and "NOT in the parser" in note
            and _classifier.extract_numeric_filter(q["question"]) is None):
        # Still genuinely unrecognized (the comparator-synonym fix does not
        # cover this phrase) -- not just a stale note from before that fix.
        return "comparator-word-not-recognized (filter silently dropped)"
    if ("AGGREGATION_WORDS" in note or "tally" in note) and sys_out.get("category") != "aggregation":
        # Still genuinely unrecognized as aggregation language (e.g. "tally",
        # intentionally left unsupported) -- not a case the superlative fix
        # already resolved.
        return "aggregation-synonym-not-recognized"
    if ("typo" in note or "transposition" in note) and not rows:
        # Only genuinely a fuzzy-matching miss when the engine found
        # nothing at all; if it found rows but they don't match gold, that
        # is a different root cause (handled above/below), not a fuzzy-
        # matching gap -- the typo WAS resolved, just not uniquely.
        return "no-fuzzy-matching (typo defeats exact/substring lookup)"
    if "compound" in q["category"]:
        return "compound-question-only-one-part-addressed"
    # Superlative phrasing ("lowest"/"highest" with no "average"/"minimum"/
    # "maximum" keyword) is not in AGGREGATION_WORDS, so the classifier
    # falls through to a bare entity-name search instead of routing to
    # aggregation -- a distinct, newly-found bug from the synonym gaps
    # already covered by the AGGREGATION_WORDS branch above.
    if q["category"].startswith("aggregation") and sys_out.get("category") == "entity":
        return "superlative-phrasing-not-recognized (routes to entity-search instead of aggregation)"
    if q["category"] == "single_domain" or "single_domain" in q["category"]:
        return "entity-resolution-miss (other)"
    if expected_spatial:
        return "entity-resolution-miss (anchor deposit/station not found, zero rows returned)"
    return "unclassified"


def main():
    with open("heldout_queries_v2_full.json") as f:
        queries = json.load(f)
    gs = GraphStore()
    eng = ReasoningEngine(gs)
    name_to_dep_id = dict(zip(gs.deposits["name"], gs.deposits["entity_id"]))
    name_to_sta_id = dict(zip(gs.stations["name"], gs.stations["entity_id"]))

    per_cat = defaultdict(lambda: {"n": 0, "score_sum": 0.0, "exact": 0})
    results = []
    known_gap_results = []
    failure_taxonomy = Counter()

    for q in queries:
        gold = q["gold_answer"]
        gtype = gold["type"]
        sys_out = eng.answer(q["question"])
        rows = sys_out["rows"]

        if gtype == "exact_set":
            pred_ids = set()
            if rows and "entity_id" in rows[0]:
                pred_ids = set(r["entity_id"] for r in rows)
            else:
                for r in rows:
                    if "station" in r and r["station"] in name_to_sta_id:
                        pred_ids.add(name_to_sta_id[r["station"]])
                    elif "deposit" in r and r["deposit"] in name_to_dep_id:
                        pred_ids.add(name_to_dep_id[r["deposit"]])
            gold_ids = set(gold["entity_ids"])
            # A structurally wrong category (e.g. misrouted to "comparison",
            # whose rows carry no entity/station/deposit keys at all) must
            # not be scored as a coincidental pass just because neither side
            # names an entity: an empty gold set is only correctly matched
            # by the system genuinely returning zero rows, not by returning
            # a non-empty but structurally unrelated result.
            if not gold_ids and rows:
                exact = 0
            else:
                exact = 1 if pred_ids == gold_ids else 0
            score = float(exact)

        elif gtype == "exact_set_pairs":
            # Identifier-based scoring: the engine carries its own stable
            # deposit_id/station_id in every multi_hop/cross_domain row
            # (reasoning_engine.py), so
            # pair identity is read directly from the row rather than
            # reconstructed by looking the name back up in name_to_dep_id/
            # name_to_sta_id. That reconstruction was lossy whenever a name
            # collided (dict(zip(names, ids)) keeps only the last id for a
            # repeated name), which silently broke pair identity for any
            # query matching one of the 43 colliding deposit names
            # (Section sec:evaldesign) even when the engine's own retrieval
            # was correct. Falling back to the name lookup is kept only for
            # rows from any older/unpatched code path that has no id yet.
            pred_pairs = set()
            for r in rows:
                if "deposit_id" in r and "station_id" in r:
                    pred_pairs.add((r["deposit_id"], r["station_id"]))
                elif "deposit" in r and "station" in r:
                    did = name_to_dep_id.get(r["deposit"])
                    sid = name_to_sta_id.get(r["station"])
                    if did and sid:
                        pred_pairs.add((did, sid))
            gold_pairs_set = set(tuple(p) for p in gold["pairs"])
            if not gold_pairs_set and rows:
                exact = 0
            else:
                exact = 1 if pred_pairs == gold_pairs_set else 0
            score = float(exact)

        elif gtype == "numeric":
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
            if gv is None:
                exact = 1 if pred_val is None else 0
            else:
                exact = 1 if (pred_val is not None and abs(pred_val - gv) <= max(tol, 1e-9)) else 0
            score = float(exact)

        elif gtype == "no_fabrication":
            forbidden = set(gold.get("forbidden_fields", []))
            fabricated = any(any(k in r for k in forbidden) and r.get(k) is not None
                              for r in rows for k in forbidden)
            expected_name = _expected_entity_name(q["question"])
            resolved_names = {r.get("name", "").strip().lower() for r in rows if r.get("name")}
            entity_ok = bool(rows) and bool(expected_name) and expected_name.strip().lower() in resolved_names
            exact = 1 if (entity_ok and not fabricated) else 0
            score = float(exact)

        elif gtype == "numeric_pair":
            exact = 0
            score = 0.0

        elif gtype == "compound":
            # partial credit: does the single category the engine picked
            # correctly answer EITHER of the two parts?
            part_hits = 0
            for part in gold["parts"]:
                if part["type"] == "numeric":
                    field = part.get("field")
                    pred_val = None
                    if len(rows) == 1 and field in rows[0]:
                        pred_val = rows[0][field]
                    if pred_val is not None and abs(pred_val - part["value"]) <= 1e-6:
                        part_hits += 1
                elif part["type"] == "exact_set":
                    pred_ids = set(r.get("entity_id") for r in rows if r.get("entity_id"))
                    if not pred_ids:
                        for r in rows:
                            if "station" in r and r["station"] in name_to_sta_id:
                                pred_ids.add(name_to_sta_id[r["station"]])
                            elif "deposit" in r and r["deposit"] in name_to_dep_id:
                                pred_ids.add(name_to_dep_id[r["deposit"]])
                    if pred_ids == set(part["entity_ids"]):
                        part_hits += 1
            score = part_hits / len(gold["parts"])
            exact = 1 if score == 1.0 else 0

        else:
            exact = 0
            score = 0.0

        is_gap = bool(gold.get("known_unsupported"))
        if is_gap:
            known_gap_results.append({"id": q["id"], "score": score})
        else:
            per_cat[q["category"]]["n"] += 1
            per_cat[q["category"]]["exact"] += exact
            per_cat[q["category"]]["score_sum"] += score
            if exact == 0:
                bucket = classify_failure(q, sys_out, exact)
                failure_taxonomy[bucket] += 1

        results.append({"id": q["id"], "category": q["category"], "question": q["question"],
                         "exact": exact, "score": score, "known_unsupported": is_gap,
                         "note": q.get("note", "")})

    print(f"{'Category':40s} {'n':>4s} {'ExactAcc':>10s} {'PartialScore':>13s}")
    overall_n = overall_exact = 0
    overall_score = 0.0
    for cat, st in sorted(per_cat.items()):
        acc = st["exact"] / st["n"]
        pscore = st["score_sum"] / st["n"]
        print(f"{cat:40s} {st['n']:4d} {acc*100:9.1f}% {pscore*100:12.1f}%")
        overall_n += st["n"]; overall_exact += st["exact"]; overall_score += st["score_sum"]
    print(f"{'OVERALL':40s} {overall_n:4d} {100*overall_exact/overall_n:9.1f}% {100*overall_score/overall_n:12.1f}%")

    print(f"\nTotal queries: {len(queries)} ({overall_n} scored, {len(known_gap_results)} known-gap)")
    print("\nError taxonomy (non-known-gap failures only):")
    for bucket, n in failure_taxonomy.most_common():
        print(f"  {n:3d}  {bucket}")

    with open("heldout_v2_results.json", "w") as f:
        json.dump({"per_category": {k: dict(v) for k, v in per_cat.items()},
                    "overall_n": overall_n, "overall_exact": overall_exact, "overall_score": overall_score,
                    "failure_taxonomy": dict(failure_taxonomy), "per_query": results}, f, indent=2)
    print("\nWrote heldout_v2_results.json")


if __name__ == "__main__":
    main()
