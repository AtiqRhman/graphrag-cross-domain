"""
C3 (part 2): scaling behavior of the most expensive query path
(multi-hop: NEAR + HAS_MEASUREMENT + value filter), measured directly by
re-running the real _multi_hop() code at each of the six proximity
thresholds already reported in Table~\\ref{tab:sensitivity} (Section
sec:sensitivity), using the corrected deposit-station pair counts at
each threshold as the real independent variable. No synthetic data --
these are the same raw CMiO/GRQA records used throughout.
"""
import time
from data_layer import GraphStore
from reasoning_engine import ReasoningEngine

gs = GraphStore()
eng = ReasoningEngine(gs)

thresholds = [5, 10, 25, 50, 75, 100]
print(f"{'km':>4s} {'pairs_in_mask':>14s} {'latency_ms':>12s}")
results = []
for km in thresholds:
    q = f"Which mineral deposits within {km} km are near water stations with pH above 7.0?"
    t0 = time.perf_counter()
    out = eng.answer(q)
    dt = (time.perf_counter() - t0) * 1000
    import numpy as np
    n_pairs = int((gs.dist_km <= km).sum())
    print(f"{km:4d} {n_pairs:14,d} {dt:12.2f}")
    results.append({"km": km, "pairs_in_mask": n_pairs, "latency_ms": dt})

import json
with open("scaling_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nWrote scaling_results.json")
