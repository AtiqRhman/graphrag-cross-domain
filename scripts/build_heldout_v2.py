"""
A1/A3 expansion: adds a second, independently-constructed batch of
held-out queries on top of the frozen v1 set (heldout_queries_v1.json,
ids h001-h059, left untouched so all v1 results remain valid and
comparable), pushing total count toward the plan's 120-200 minimum and
specifically targeting A3's ask for robustness testing beyond
hand-phrased, templated questions: naturalistic rephrasings, adversarial
phrasing, typos, and compound questions, rather than more of the same
eight query-category templates.

As with v1, every gold answer here is computed directly from the raw
data via independent code, never by calling the reasoning engine, and
the new ids (h060+) never reuse or overlap v1.

This batch deliberately probes two specific implementation details
found by reading reasoning_engine.py's classifier helpers, not by
guessing: extract_distance_km() only matches the literal pattern
"within N km" (anything else silently falls back to a 10km default),
and extract_numeric_filter() only recognizes a fixed list of comparator
words (above/below/over/under/greater than/less than -- "at least",
"no more than", "exceeds" etc. are not recognized and the filter is
silently dropped). Testing these honestly, with correctly independent
gold answers regardless of what the buggy parser would produce, is
exactly the kind of robustness testing A3 asks for.
"""
import json
import re
import numpy as np
import pandas as pd
from data_layer import GraphStore

gs = GraphStore()
deposits = gs.deposits
stations = gs.stations
measurements = gs.measurements
dist = gs.dist_km
meas_by_station = gs._meas_by_station

queries = []
qid = 59  # continue after h059


def add(category, question, gold, note=""):
    global qid
    qid += 1
    queries.append({
        "id": f"h{qid:03d}", "category": category, "question": question,
        "gold_answer": gold, "tolerance": gold.get("_tolerance"), "note": note,
    })


# ---------------------------------------------------------------------
# 1. Spatial/multi-hop distance phrased WITHOUT the "within N km" pattern
#    -- true gold uses the actually-requested distance; the parser's
#    extract_distance_km() regex only matches "within N km" and silently
#    falls back to a 10km default for anything else, so these are
#    expected to systematically fail unless the stated distance happens
#    to be 10km. This is reported as a found, disclosed parser gap, not
#    fixed, consistent with this revision's two-day scope decision.
# ---------------------------------------------------------------------
phrasings = [
    ("Find water stations less than {km} km from the deposit {name}", "lt"),
    ("Which water stations are closer than {km} km to {name}?", "lt"),
    ("Show stations no more than {km} km away from {name}", "lt"),
    ("List water stations within a {km} kilometre radius of {name}", "exact_wordform"),
    ("Find stations in the vicinity of {name}, say {km} km or so", "approx"),
]
sample_deps = deposits.sample(5, random_state=11)
for (template, kind), (_, r) in zip(phrasings, sample_deps.iterrows()):
    km = [15, 20, 8, 30, 12][len(queries) % 5]
    di = gs._dep_idx[r["entity_id"]]
    close = np.nonzero(dist[di, :] <= km)[0]
    gold_ids = sorted(stations["entity_id"].iloc[close].tolist())
    q = template.format(km=km, name=r["name"])
    add("spatial_naturalistic", q,
        {"type": "exact_set", "entity_ids": gold_ids},
        note=f"distance phrased without the literal 'within {km} km' pattern the parser expects; "
             f"parser is expected to fall back to its 10km default here, a known, disclosed gap "
             f"in extract_distance_km(), not newly introduced for this test")

# ---------------------------------------------------------------------
# 2. Multi-hop / cross-domain-filtering with numeric comparators OUTSIDE
#    the parser's recognized word list (above/below/over/under/greater
#    than/less than). True gold still applies the comparator correctly;
#    the parser is expected to return no numeric filter at all for these,
#    not to misapply a different threshold.
# ---------------------------------------------------------------------
unsupported_comparators = [
    ("at least", "gte", 8.8), ("no more than", "lte", 6.1),
    ("exceeding", "gt", 9.0), ("surpassing", "gt", 8.5), ("under", "lt", 6.3),
]
# NOTE: "under" IS actually supported by the parser (maps to "lt") -- included
# deliberately as a control case expected to still work, for contrast.
for (phrase, direction, thresh), km in zip(unsupported_comparators, [10, 5, 15, 20, 8]):
    di2, si2 = np.nonzero(dist <= km)
    gold_pairs = []
    for d, s in zip(di2, si2):
        sid = stations["id"].iloc[s]
        m = meas_by_station.get(sid)
        if m is None:
            continue
        if direction in ("gt", "gte"):
            hit = m[m["value"] >= thresh] if direction == "gte" else m[m["value"] > thresh]
        else:
            hit = m[m["value"] <= thresh] if direction == "lte" else m[m["value"] < thresh]
        if len(hit) > 0:
            gold_pairs.append((deposits["entity_id"].iloc[d], stations["entity_id"].iloc[s]))
    gold_pairs = sorted(set(gold_pairs))
    q = f"Which deposits within {km} km of a water station have pH {phrase} {thresh}?"
    add("cross_domain_filtering_naturalistic", q,
        {"type": "exact_set_pairs", "pairs": gold_pairs, "total_pairs": len(gold_pairs)},
        note=f"comparator phrase '{phrase}' " +
             ("IS in the parser's recognized word list (control case)" if phrase in ("under",)
              else "is NOT in the parser's recognized comparator list -- expected to silently drop the filter"))

# ---------------------------------------------------------------------
# 3. Aggregation phrased with synonyms, some supported some not, to
#    stress-test AGGREGATION_WORDS coverage rather than guess at it.
# ---------------------------------------------------------------------
agg_phrasings = [
    ("What's the mean pH value across all stations?", "avg_value", float(measurements["value"].mean())),
    ("Give me the tally of pH readings in the dataset", None, None),  # "tally" not recognized
    ("What's the lowest pH ever recorded?", "min_value", float(measurements["value"].min())),
    ("What's the highest pH on record?", "max_value", float(measurements["value"].max())),
    ("Add up the total number of pH measurements", "count", int(len(measurements))),
    ("On average, what is the pH reading?", "avg_value", float(measurements["value"].mean())),
    ("How many readings do you have in total?", "count", int(len(measurements))),
]
for q, field, val in agg_phrasings:
    if field is None:
        add("aggregation_naturalistic", q,
            {"type": "numeric", "value": None, "field": None, "_tolerance": 0},
            note="phrase 'tally' is not in AGGREGATION_WORDS -- correct behavior is either "
                 "resolving to an aggregation anyway (graceful) or an explicit no-match/abstention, "
                 "NOT silently returning an unrelated entity-lookup result; gold is None to test "
                 "that the system does not fabricate a number here either")
    else:
        tol = 0.01 if field == "avg_value" else (0.001 if "value" in field else 0)
        add("aggregation_naturalistic", q,
            {"type": "numeric", "value": val, "field": field, "_tolerance": tol})

# ---------------------------------------------------------------------
# 4. Entity lookup with naturalistic wrappers, trailing clauses, and
#    case variation (tests extract_entity_term()'s robustness to
#    sentence structure, not just the name itself).
# ---------------------------------------------------------------------
dep_sample2 = deposits.sample(6, random_state=12)
wrappers = [
    "Could you tell me about the deposit {name}?",
    "I'm looking for information on {name}, which is a mineral deposit.",
    "please show me {name}",  # lowercase, no punctuation
    "{name} -- what deposit record do you have for it?",
    "Do you have any data on the deposit called {name}, located somewhere in the dataset?",
    "{NAME_UPPER}",  # all-caps, bare name
]
for wrapper, (_, r) in zip(wrappers, dep_sample2.iterrows()):
    q = wrapper.format(name=r["name"], NAME_UPPER=str(r["name"]).upper())
    add("single_domain_naturalistic", q,
        {"type": "exact_set", "entity_ids": [r["entity_id"]]},
        note="tests entity-term extraction against sentence wrappers/case variation around the same real name")

# ---------------------------------------------------------------------
# 5. Entity lookup with typos / minor misspellings -- adversarial,
#    expected to fail since the engine does exact-match-first then
#    substring-containment fallback, with no fuzzy/edit-distance
#    matching at all. True gold is still the correct entity; the
#    absence of fuzzy matching is reported as a disclosed, found
#    limitation, not fixed in this revision.
# ---------------------------------------------------------------------
dep_sample3 = deposits.sample(5, random_state=13)


def typo(name):
    s = str(name)
    if len(s) < 4:
        return s
    i = len(s) // 2
    return s[:i] + s[i+1] + s[i] + s[i+2:]  # swap two adjacent interior characters


for _, r in dep_sample3.iterrows():
    misspelled = typo(r["name"])
    if misspelled == r["name"]:
        continue
    add("single_domain_adversarial", f"Show me the deposit named {misspelled}",
        {"type": "exact_set", "entity_ids": [r["entity_id"]]},
        note=f"one-character-transposition typo of the real name '{r['name']}' -> '{misspelled}'; "
             f"engine has no fuzzy/edit-distance matching, so this is expected to return an empty "
             f"result (a false negative) rather than resolving to the intended entity -- a disclosed, "
             f"found limitation, not fixed in this revision")

# ---------------------------------------------------------------------
# 6. Compound / multi-part questions (two sub-questions in one query).
#    Gold captures BOTH parts; correct behavior would answer both, but
#    the engine classifies a question into exactly one category, so
#    only one part (if any) is expected to be addressed.
# ---------------------------------------------------------------------
dep4 = deposits.sample(3, random_state=14).iloc[0]
di4 = gs._dep_idx[dep4["entity_id"]]
close4 = np.nonzero(dist[di4, :] <= 25)[0]
gold_stations_4 = sorted(stations["entity_id"].iloc[close4].tolist())
add("compound_naturalistic",
    f"What is the average pH across all stations, and also which stations are within 25 km of {dep4['name']}?",
    {"type": "compound", "parts": [
        {"type": "numeric", "value": float(measurements["value"].mean()), "field": "avg_value"},
        {"type": "exact_set", "entity_ids": gold_stations_4},
    ]},
    note="two-part compound question; engine routes to exactly one category/plan, so correctly "
         "answering only one part (and ideally noting the other was not addressed) is the best "
         "achievable outcome, not a full pass -- scored as partial credit, see scorer_v2.py")

dep5 = deposits.sample(3, random_state=15).iloc[0]
add("compound_naturalistic",
    f"How many water stations are there in total, and what is {dep5['name']}'s deposit record?",
    {"type": "compound", "parts": [
        {"type": "numeric", "value": int(len(stations)), "field": "count"},
        {"type": "exact_set", "entity_ids": [dep5["entity_id"]]},
    ]},
    note="two-part compound question mixing a global count with a named entity lookup")

# ---------------------------------------------------------------------
# 7. More missing-attribute / out-of-scope robustness, naturalistic
#    phrasing, including attributes that sound plausible but are not in
#    either schema at all (not just cross-domain-swapped attributes).
# ---------------------------------------------------------------------
dep6 = deposits.sample(4, random_state=16)
sta6 = stations.sample(4, random_state=17)
for _, r in dep6.iterrows():
    add("missing_attribute_naturalistic", f"What's the annual rainfall recorded at the deposit {r['name']}?",
        {"type": "no_fabrication", "forbidden_fields": ["value", "rainfall"]},
        note="rainfall is not in the minerals schema OR the water schema -- fully out-of-scope attribute, not just cross-domain-swapped")
for _, r in sta6.iterrows():
    add("missing_attribute_naturalistic", f"Can you tell me the elevation of the station {r['name']}?",
        {"type": "no_fabrication", "forbidden_fields": ["value", "elevation"]},
        note="elevation is not recorded in the GRQA schema used here")

# ---------------------------------------------------------------------
# 8. A few more straightforward (non-adversarial) queries per thin
#    categories, purely to push total count toward the plan's 120-query
#    minimum without diluting quality -- same independent-gold method as
#    v1's matching categories.
# ---------------------------------------------------------------------
for _, r in deposits.sample(8, random_state=21).iterrows():
    add("single_domain", f"Show me the deposit named {r['name']}",
        {"type": "exact_set", "entity_ids": [r["entity_id"]]})
for _, r in stations.sample(8, random_state=22).iterrows():
    add("single_domain", f"Show me the water station named {r['name']}",
        {"type": "exact_set", "entity_ids": [r["entity_id"]]})
for km in [15, 20, 35]:
    n_pairs = int((dist <= km).sum())
    add("cross_domain", f"How many mineral deposits are within {km} km of a water monitoring station?",
        {"type": "numeric", "value": n_pairs, "_tolerance": 0})
for _, r in deposits.sample(6, random_state=23).iterrows():
    di = gs._dep_idx[r["entity_id"]]
    km = 50
    close = np.nonzero(dist[di, :] <= km)[0]
    gold_ids = sorted(stations["entity_id"].iloc[close].tolist())
    add("spatial", f"Find water stations within {km} km of the deposit {r['name']}",
        {"type": "exact_set", "entity_ids": gold_ids})

print(f"Built {len(queries)} new (v2) held-out queries")
from collections import Counter
print(Counter(q["category"] for q in queries))

with open("heldout_queries_v1.json") as f:
    v1 = json.load(f)
full = v1 + queries
with open("heldout_queries_v2_full.json", "w") as f:
    json.dump(full, f, indent=2, default=str)
with open("heldout_queries_v2_additions_only.json", "w") as f:
    json.dump(queries, f, indent=2, default=str)
print(f"Total combined (v1 + v2): {len(full)} queries")
print(f"Wrote heldout_queries_v2_full.json and heldout_queries_v2_additions_only.json")
