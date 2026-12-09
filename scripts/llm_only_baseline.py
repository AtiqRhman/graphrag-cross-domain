"""
LLM-only baseline: the same 49-query frozen held-out core, with NO graph
evidence at all -- the question is sent directly to gpt-6.1-terra and the
model must answer from its own parametric knowledge alone, exactly
mirroring the LLM-only pathway Davarpanah et al. report collapsing to 0%
exact-match on their own query set. Scored with the identical score_cm()
containment/tolerance logic used for the system's own CM audit
(d2_synthesis_audit.py), so the figure is directly comparable to this
paper's own CM numbers, not a new, unprincipled scoring method.
"""
import json
import sys
import time

sys.path.insert(0, "/mnt/attach/outputs/rebuild")
from data_layer import GraphStore
from d2_synthesis_audit import client, MODEL, score_cm

with open("heldout_queries_v1.json") as f:
    queries = json.load(f)
scored = [q for q in queries if not q["gold_answer"].get("known_unsupported")]
print("scored (non-known-gap) queries:", len(scored))

gs = GraphStore()
name_to_dep_id = dict(zip(gs.deposits["name"], gs.deposits["entity_id"]))
name_to_sta_id = dict(zip(gs.stations["name"], gs.stations["entity_id"]))
dep_id_to_name = dict(zip(gs.deposits["entity_id"], gs.deposits["name"]))
sta_id_to_name = dict(zip(gs.stations["entity_id"], gs.stations["name"]))


def call_llm_blind(question, retries=3):
    prompt = (
        "Answer the following question as accurately as you can from your "
        "own knowledge. If you do not know or cannot determine the answer, "
        "say so explicitly rather than guessing.\n\nQuestion: " + question
    )
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}]
            )
            return resp.choices[0].message.content
        except Exception as e:
            if attempt == retries - 1:
                return f"[LLM_CALL_FAILED: {e}]"
            time.sleep(2 * (attempt + 1))


results = []
n_correct = 0
for i, q in enumerate(scored):
    answer = call_llm_blind(q["question"])
    score = score_cm(q, answer, name_to_dep_id, name_to_sta_id, dep_id_to_name, sta_id_to_name)
    n_correct += score["cm"]
    results.append({"id": q["id"], "category": q["category"], "question": q["question"],
                     "answer": answer, "score": score})
    print(f"[{i+1}/{len(scored)}] {q['id']} ({q['category']}) cm={score['cm']}")

with open("llm_only_baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nLLM-only baseline: {n_correct}/{len(scored)} = {100*n_correct/len(scored):.1f}%")
