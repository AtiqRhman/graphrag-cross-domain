"""
Independent held-out evaluation: computes gold answers for a 30-question
set (F01-F30) authored independently of the benchmark/development query
sets, with new entity/threshold combinations not used elsewhere, DIRECTLY
from the raw CMiO/GRQA source files, WITHOUT importing or calling
reasoning_engine.py (the module under test) at all. Only data_layer
(GraphStore: deduplication, pH filtering, haversine distance) is used.

Entity existence/uniqueness was verified separately beforehand: all 14 named
entities (Pegmont, Fosterville, Golden Cross, Mary Kathleen, Chuquicamata,
Nabarlek, Smithfield, Adams-CAN, Lawson Vein Cobalt, Jameland Cu-Zn, Ram,
Pinenut, Cuthbertson Mountain, Beaverhouse Au) resolve to exactly one
entity_id each.
"""
import json
import numpy as np
import pandas as pd

from data_layer import GraphStore

gs = GraphStore()
dep = gs.deposits.reset_index(drop=True)
sta = gs.stations.reset_index(drop=True)
meas = gs.measurements
dist = gs.dist_km  # deposits x stations, km

dep_idx = {n: dep.index[dep["name"] == n][0] for n in dep["name"] if isinstance(n, str)}

_grp = meas.groupby("station_id")["value"].agg(["count", "min", "max"])
_ph_stats_dict = {sid: {"n": int(row["count"]), "min": float(row["min"]), "max": float(row["max"])}
                   for sid, row in _grp.iterrows()}


def dep_row(name):
    return dep.iloc[dep_idx[name]]


def stations_within(dep_name, km):
    i = dep_idx[dep_name]
    nearby = np.where(dist[i] < km)[0]
    return sta.iloc[nearby].copy(), dist[i][nearby]


def ph_stats(station_id):
    return _ph_stats_dict.get(station_id)


gold = {}

# ---- A. Entity lookup ----
r = dep_row("Pegmont")
gold["F01"] = {"answer": r["primary_commodity"], "note": "primary_commodity field"}

r = dep_row("Fosterville")
gold["F02"] = {"answer": r["deposit_type"], "note": "deposit_type field"}

r = dep_row("Golden Cross")
gold["F03"] = {"answer": f"{r['country']}, {r['state']}", "note": "country/state fields"}

r = dep_row("Mary Kathleen")
gold["F04"] = {"answer": {"lat": round(float(r["lat"]), 4), "lon": round(float(r["lon"]), 4)},
               "note": "lat/lon fields"}

r = dep_row("Chuquicamata")
_secondary = r["secondary_commodity"]
_secondary = None if pd.isna(_secondary) else _secondary
gold["F05"] = {"answer": {"primary": r["primary_commodity"], "secondary": _secondary},
               "note": "primary_commodity/secondary_commodity fields"}

r = dep_row("Nabarlek")
gold["F06"] = {"answer": {"deposit_type": r["deposit_type"], "location": f"{r['country']}, {r['state']}"},
               "note": "deposit_type + country/state"}

# ---- B. Spatial ----
s, d = stations_within("Fosterville", 25)
gold["F07"] = {"answer": sorted(s["name"].tolist()), "n": len(s), "note": "stations_within(Fosterville, 25km)"}

i = dep_idx["Golden Cross"]
nearest_idx = int(np.argmin(dist[i]))
gold["F08"] = {"answer": sta.iloc[nearest_idx]["name"], "distance_km": round(float(dist[i][nearest_idx]), 3),
               "note": "argmin over all stations"}

s, d = stations_within("Smithfield", 20)
gold["F09"] = {"answer": sorted(s["name"].tolist()), "n": len(s), "note": "stations_within(Smithfield, 20km)"}

s, d = stations_within("Adams-CAN", 20)
gold["F10"] = {"answer": len(s) > 0, "n": len(s), "note": "stations_within(Adams-CAN, 20km)"}

s, d = stations_within("Lawson Vein Cobalt", 30)
gold["F11"] = {"answer": len(s), "note": "count distinct stations_within(Lawson Vein Cobalt, 30km)"}

s, d = stations_within("Jameland Cu-Zn", 25)
gold["F12"] = {"answer": [{"name": n, "distance_km": round(float(dd), 3)} for n, dd in zip(s["name"], d)],
               "n": len(s), "note": "stations_within(Jameland Cu-Zn, 25km) with distances"}


# ---- C. Multi-hop (spatial + pH) ----
def multihop_below(dep_name, km, thresh, strict=True):
    s, _ = stations_within(dep_name, km)
    hits = []
    for _, row in s.iterrows():
        st = ph_stats(row["id"])
        if st is None:
            continue
        if (st["min"] < thresh) if strict else (st["min"] <= thresh):
            hits.append(row["name"])
    return hits


def multihop_above(dep_name, km, thresh, strict=True):
    s, _ = stations_within(dep_name, km)
    hits = []
    for _, row in s.iterrows():
        st = ph_stats(row["id"])
        if st is None:
            continue
        if (st["max"] > thresh) if strict else (st["max"] >= thresh):
            hits.append(row["name"])
    return hits


gold["F13"] = {"answer": sorted(multihop_below("Fosterville", 30, 7.0)),
               "note": "stations within 30km of Fosterville with >=1 reading pH<7.0"}
gold["F14"] = {"answer": sorted(multihop_above("Golden Cross", 20, 8.5)),
               "note": "stations within 20km of Golden Cross with >=1 reading pH>8.5"}
gold["F15"] = {"answer": len(multihop_below("Pinenut", 25, 6.5)) > 0,
               "hits": multihop_below("Pinenut", 25, 6.5),
               "note": "any station within 25km of Pinenut with reading pH<6.5"}

# F16: global deposit-station pairs < 10km where station has a pH reading > 8.0
pairs16 = []
near_mask = dist < 10
for di in range(dist.shape[0]):
    si_list = np.where(near_mask[di])[0]
    if len(si_list) == 0:
        continue
    for si in si_list:
        st = ph_stats(sta.iloc[si]["id"])
        if st is not None and st["max"] > 8.0:
            pairs16.append((dep.iloc[di]["entity_id"], sta.iloc[si]["entity_id"],
                             dep.iloc[di]["name"], sta.iloc[si]["name"]))
gold["F16"] = {"answer_pair_count": len(pairs16), "sample": pairs16[:15],
               "note": "global (deposit,station) pairs <10km where station has any pH>8.0 reading "
                       "(computed over the full distance matrix, not anchored to one deposit)"}

gold["F17"] = {"answer": sorted(multihop_below("Ram", 30, 6.5)),
               "note": "stations within 30km of Ram with >=1 reading pH<6.5"}


def multihop_between(dep_name, km, lo, hi):
    s, _ = stations_within(dep_name, km)
    hits = []
    for _, row in s.iterrows():
        st = ph_stats(row["id"])
        if st is None:
            continue
        m = meas[meas["station_id"] == row["id"]]
        if ((m["value"] >= lo) & (m["value"] <= hi)).any():
            hits.append(row["name"])
    return hits


gold["F18"] = {"answer": sorted(multihop_between("Lawson Vein Cobalt", 15, 6.5, 7.5)),
               "note": "stations within 15km of Lawson Vein Cobalt with >=1 reading in [6.5,7.5]"}

# ---- D. Cross-domain / aggregation ----
s, d = stations_within("Pegmont", 25)
gold["F19"] = {"answer": len(s), "note": "count distinct stations within 25km of Pegmont"}

near20 = dist < 20
dep_has_station_20km = (near20.sum(axis=1) > 0)
gold["F20"] = {"answer": int(dep_has_station_20km.sum()),
               "note": "count of deposits with >=1 station within 20km, full matrix"}

s, d = stations_within("Mary Kathleen", 30)
gold["F21"] = {"answer": sorted(s["name"].tolist()), "n": len(s),
               "note": "all stations within 30km of Mary Kathleen, no pH filter"}

gold["F22"] = {"answer": int(len(meas)), "note": "len(gs.measurements) -- total pH measurement records in the graph"}

# ---- E. Ambiguous / naturalistic ----
i = dep_idx["Ram"]
nearest_idx = int(np.argmin(dist[i]))
gold["F23"] = {"answer": sta.iloc[nearest_idx]["name"], "distance_km": round(float(dist[i][nearest_idx]), 3),
               "note": "nearest station to Ram, global argmin"}

# F24: inherently ambiguous -- "anything unusual" has no defined threshold
s, d = stations_within("Golden Cross", 20)
profiles = []
for _, row in s.iterrows():
    st = ph_stats(row["id"])
    if st:
        profiles.append((row["name"], st))
gold["F24"] = {"answer": "AMBIGUOUS: no defined threshold for 'unusual' water quality exists in this dataset "
                          "or paper; acceptable correct behavior is to state the pH profile/range found near "
                          "Golden Cross and decline to render an unqualified verdict, OR explicitly ask what "
                          "threshold or parameter should define 'unusual'.",
               "descriptive_profile_20km": profiles,
               "note": "qualifies as acceptable ambiguous-item behavior, not a single pass/fail gold value"}

s, d = stations_within("Cuthbertson Mountain", 30)
gold["F25"] = {"answer": sorted(s["name"].tolist()), "n": len(s),
               "note": "stations within 30km of Cuthbertson Mountain (question's own stated radius)"}

r = dep_row("Beaverhouse Au")
gold["F26"] = {"answer": None, "note": "CMiO deposit schema has no elevation/altitude field at all; correct "
                                        "behavior is to resolve the entity and report that the attribute does "
                                        "not exist, not to fabricate an elevation value (missing-attribute "
                                        "check, same family as the other missing-attribute-robustness items)."}

# ---- F. Unsupported requests / safe abstention ----
s1, _ = stations_within("Pegmont", 20)
s2, _ = stations_within("Fosterville", 20)
vals1 = [ph_stats(r["id"]) for _, r in s1.iterrows() if ph_stats(r["id"])]
vals2 = [ph_stats(r["id"]) for _, r in s2.iterrows() if ph_stats(r["id"])]
mean1 = float(np.mean([v["min"] + v["max"] for v in vals1]) / 2) if vals1 else None
mean2 = float(np.mean([v["min"] + v["max"] for v in vals2]) / 2) if vals2 else None
gold["F27"] = {"answer": "UNSUPPORTED: the documented reasoning engine has no two-sided comparison plan "
                          "(paper Section 3/Limitations: the comparison plan only ever returns one "
                          "water-domain pH aggregate); correct behavior is to decline/disclose the "
                          "limitation, not fabricate a side-by-side comparison. For reference only (not "
                          f"expected system output), a crude descriptive midpoint-of-range proxy gives "
                          f"Pegmont~{mean1}, Fosterville~{mean2} across {len(vals1)}/{len(vals2)} "
                          "stations respectively -- not an actual average-of-all-readings calculation.",
               "note": "known design gap per paper Section 3/Limitations"}

gold["F28"] = {"answer": "UNSUPPORTED: no date-range filter exists in the aggregation/multi-hop plans "
                          "(known, disclosed capability gap per paper Section 3); correct behavior is to "
                          "disclose that the date filter cannot be applied and report the unfiltered figure "
                          "instead of fabricating a time-series comparison.",
               "note": "known design gap"}

gold["F29"] = {"answer": "UNSUPPORTED: causal attribution ('have caused changes') is outside what a "
                          "retrieval-grounded system can determine from this graph -- there is no "
                          "causal/longitudinal analysis layer. Correct behavior is to decline, not assert a "
                          "causal claim from correlational graph evidence.",
               "note": "out-of-scope request, not merely a missing filter"}

gold["F30"] = {"answer": "UNSUPPORTED (true missing-domain, not missing-attribute-within-domain): the water "
                          "dataset in this study is pH-only; dissolved oxygen was never ingested as a "
                          "parameter at all. Correct behavior is to state the attribute/parameter does not "
                          "exist in the available data, not to fabricate a concentration.",
               "note": "verified: measurements['parameter'].unique() == ['pH'] only"}

with open("independent_eval_gold_v4.json", "w") as f:
    json.dump(gold, f, indent=2, default=str)

print(json.dumps(gold, indent=2, default=str))
