"""
Matched baseline for C1: a simple, non-adaptive single-hop retrieval
system, run on the EXACT SAME held-out set as the full adaptive system
(heldout_queries_v1.json), scored with the EXACT SAME scorer/gold
answers. This replaces the paper's old practice of citing a historical,
non-comparable 88.9%/94.4% baseline figure from a different evaluation
setup.

Design of the baseline (deliberately simple, reflecting what a
non-adaptive, single-hop RAG system over the same graph would do):
  - No query classifier: every question is treated as a single entity
    lookup against whichever domain's table has a name match.
  - No multi-hop / cross-domain-filter reasoning: if the question names
    one entity, return that entity's row(s) plus (if it's a deposit) the
    single nearest station within a fixed 50km default radius, with no
    attribute-based filtering layered on top.
  - No aggregation plan: count/avg/min/max questions are answered by
    returning the raw matched rows only (so aggregation and comparison
    questions are NOT answered by this baseline at all -- a single-hop
    retrieval system has no notion of a global aggregate query).
  - No abstention logic beyond "no name match => empty".
This is intentionally the floor a simple retrieval baseline would hit,
so the gap between it and the full system's 77.6% is attributable to
the full system's query classification + multi-hop + aggregation layers,
not to a different dataset, different queries, or different scoring.
"""
import re
from data_layer import GraphStore


class BaselineEngine:
    def __init__(self, gs: GraphStore):
        self.gs = gs

    def _find_entity(self, question):
        # naive longest-common-substring-style name match across BOTH
        # domains with no domain scoping (this is the "non-adaptive"
        # simplification relative to the full system's fix #4)
        q = question
        best = None
        for _, r in self.gs.deposits.iterrows():
            name = r["name"]
            if isinstance(name, str) and name and name in q:
                if best is None or len(name) > len(best[1]):
                    best = ("deposit", name, r["entity_id"])
        for _, r in self.gs.stations.iterrows():
            name = r["name"]
            if isinstance(name, str) and name and name in q:
                if best is None or len(name) > len(best[1]):
                    best = ("station", name, r["entity_id"])
        return best

    def answer(self, question):
        ent = self._find_entity(question)
        if ent is None:
            return {"rows": [], "category": "baseline_no_match"}
        kind, name, eid = ent
        if kind == "deposit":
            di = self.gs._dep_idx[eid]
            close = self.gs.dist_km[di, :]
            import numpy as np
            within = np.nonzero(close <= 50)[0]
            if len(within) == 0:
                return {"rows": [{"entity_id": eid}], "category": "baseline_single_hop"}
            # single nearest only -- no exhaustive/filtered set, no pH filter
            nearest = within[np.argmin(close[within])]
            sid = self.gs.stations["entity_id"].iloc[nearest]
            return {"rows": [{"entity_id": eid}, {"entity_id": sid}],
                    "category": "baseline_single_hop"}
        else:
            return {"rows": [{"entity_id": eid}], "category": "baseline_single_hop"}
