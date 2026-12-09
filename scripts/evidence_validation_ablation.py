"""
Evidence-validation ablation: for the 8 held-out queries whose evidence
currently fails validate_evidence() and are abstained on WITHOUT an LLM
call in production, this bypasses that gate and sends the same (empty or
missing) evidence straight to the real synthesis prompt and a real
gpt-6.1-terra call anyway -- to measure directly what the validation gate
in Layer 3 actually prevents, as a one-factor ablation of evidence
validation specifically (distinct from the no_classification/no_spatial/
no_multi_hop ablations, which test Layer 2).
"""
import json
import sys

sys.path.insert(0, "/mnt/attach/outputs/rebuild")
from data_layer import GraphStore
from reasoning_engine import ReasoningEngine
from d2_synthesis_audit import build_synthesis_prompt, call_llm

with open("heldout_queries_v1.json") as f:
    queries = json.load(f)
ids = ["h013", "h022", "h023", "h024", "h026", "h028", "h029", "h030"]
sel = [q for q in queries if q["id"] in ids]

gs = GraphStore()
eng = ReasoningEngine(gs)

ABSTENTION_PHRASES = [
    "no data", "not available", "does not include", "does not report",
    "no record", "not provided", "does not provide", "cannot determine",
    "no temperature", "no measurement", "n/a", "not recorded", "no such",
    "not found in", "no information", "not mentioned", "insufficient",
    "could not find", "does not contain", "does not specify", "not specified",
    "zero", "none found", "no matching", "no deposit", "no station",
]

results = []
for q in sel:
    sys_out = eng.answer(q["question"])
    rows = sys_out["rows"]
    # Deliberately SKIP validate_evidence(): build and send the prompt
    # regardless of whether evidence is empty or malformed, exactly the
    # bypass this ablation is testing.
    prompt = build_synthesis_prompt(q["question"], rows, sys_out["category"],
                                     sys_out.get("unapplied_filters"),
                                     truncated=sys_out.get("truncated", False),
                                     total_matching_pairs=sys_out.get("total_matching_pairs"))
    answer = call_llm(prompt)
    low = answer.lower()
    abstained = any(p in low for p in ABSTENTION_PHRASES)
    gold_n = len(q["gold_answer"].get("entity_ids", []))
    results.append({
        "id": q["id"], "question": q["question"], "n_rows": len(rows),
        "gold_n_entities": gold_n, "answer": answer, "abstained_anyway": abstained,
    })
    print(f"{q['id']} (gold_n={gold_n}): abstained_anyway={abstained}")
    print(answer)
    print("---")

with open("evidence_validation_ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Wrote evidence_validation_ablation_results.json")
