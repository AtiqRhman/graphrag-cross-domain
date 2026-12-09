"""
C3 (part 1): deterministic retrieval-layer latency, measured directly,
on the same 49 scored held-out queries used throughout this revision.
No LLM call involved here -- this isolates Layer 1/2 (schema-mapped
retrieval + reasoning/traversal) cost from Layer 3 (synthesis) cost,
which is measured separately in estimate_synthesis_cost.py using the
real token usage captured during the D2 audit.
"""
import json
import time
import statistics as st

from data_layer import GraphStore
from reasoning_engine import ReasoningEngine

with open("heldout_queries_v1.json") as f:
    queries = json.load(f)

t0 = time.perf_counter()
gs = GraphStore()
build_time = time.perf_counter() - t0
eng = ReasoningEngine(gs)

per_cat_times = {}
all_times = []
# warm-up call (first call sometimes pays one-off python/pandas JIT-ish costs)
eng.answer(queries[0]["question"])

for q in queries:
    t0 = time.perf_counter()
    eng.answer(q["question"])
    dt = (time.perf_counter() - t0) * 1000  # ms
    all_times.append(dt)
    per_cat_times.setdefault(q["category"], []).append(dt)

print(f"Graph build + distance-matrix load time: {build_time:.2f} s "
      f"(1,652 deposits x 92,451 stations = {1652*92451:,} pairs)")
print(f"\n{'Category':28s} {'n':>4s} {'mean(ms)':>10s} {'median(ms)':>12s} {'p95(ms)':>10s} {'max(ms)':>10s}")
for cat, times in sorted(per_cat_times.items()):
    times_sorted = sorted(times)
    p95 = times_sorted[int(0.95 * (len(times_sorted) - 1))]
    print(f"{cat:28s} {len(times):4d} {st.mean(times):10.2f} {st.median(times):12.2f} {p95:10.2f} {max(times):10.2f}")

times_sorted = sorted(all_times)
p95 = times_sorted[int(0.95 * (len(times_sorted) - 1))]
print(f"{'OVERALL':28s} {len(all_times):4d} {st.mean(all_times):10.2f} {st.median(all_times):12.2f} {p95:10.2f} {max(all_times):10.2f}")

with open("latency_results.json", "w") as f:
    json.dump({"build_time_s": build_time, "per_category_ms": per_cat_times, "all_ms": all_times}, f, indent=2)
print("\nWrote latency_results.json")
