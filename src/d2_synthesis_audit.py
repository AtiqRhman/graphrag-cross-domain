"""
D2: audits the LLM-synthesis layer (Layer 3) for hallucination, unsupported
claims, and correct abstention, against the SAME frozen 49-query held-out
set (plus the 10 known-capability-gap queries) used for the EM evaluation
and the matched baseline. Reuses the exact evidence-validation and
synthesis-prompt logic from the original codebase
(system/adaptive_graphrag_dev/core/evidence.py: validate_evidence,
build_synthesis_prompt) so the prompt the LLM sees is the real one, not a
new one invented for this audit.

For every query:
  1. Run the reasoning engine to get rows + category (same as EM eval).
  2. Validate evidence with the identical validate_evidence() logic
     (ported inline below since the original takes a ReasoningPlan
     dataclass this in-memory port does not construct).
  3. If evidence is invalid (empty, or inconsistent row shape), the system
     must abstain WITHOUT calling the LLM at all -- this is
     build_grounded_response()'s actual behavior, reproduced here. This
     is itself a meaningful thing to audit: does the abstention path
     trigger correctly, or does it skip to the LLM anyway?
  4. If evidence is valid, build the real synthesis prompt and call the
     real LLM (gpt-6.1-terra, confirmed available on this account via
     client.models.list()) with no temperature override, exactly as
     llm.py does.
  5. Score correct-meaning (CM) with an automated, disclosed heuristic
     per gold type (see score_cm below) -- NOT a human-judged semantic
     score, same caveat the original paper documents for its own CM
     metric.
"""
import json
import os
import re
import sys
import time

# See scorer.py for full rationale: a
# missing-attribute answer must name the correct entity, not merely abstain
# from inventing a number -- abstaining about the WRONG entity (or about no
# entity at all) is not a correct answer.
_ENTITY_NAME_RE = re.compile(r"(?:deposit|water station|station)\s+(.+?)\s*\?\s*$", re.IGNORECASE)


def _expected_entity_name(question):
    m = _ENTITY_NAME_RE.search(question)
    return m.group(1).strip() if m else None

sys.path.insert(0, "/mnt/user-data/outputs/system/adaptive_graphrag_dev")
from data_layer import GraphStore
from reasoning_engine import ReasoningEngine
from openai import OpenAI

MODEL = "gpt-6.1-terra"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def validate_evidence(rows):
    if rows is None:
        return False, "query execution returned None"
    if len(rows) == 0:
        return False, "no matching evidence found"
    key_sets = {frozenset(r.keys()) for r in rows}
    if len(key_sets) > 1:
        return False, "inconsistent row shape across results"
    return True, None


def build_synthesis_prompt(question, rows, category, unapplied_filters=None,
                            truncated=False, total_matching_pairs=None):
    evidence_lines = "\n".join(f"- {row}" for row in rows[:25])
    filter_warning = ""
    if unapplied_filters:
        filter_list = "; ".join(unapplied_filters)
        filter_warning = f"""
IMPORTANT: The question appears to request the following, which the retrieval
step below did NOT apply when gathering this evidence: {filter_list}. The
evidence below is the UNFILTERED/GLOBAL result over all matching records, not
one scoped to that filter. Do not state any number below as if it reflects
that filter. You must say explicitly that this filter could not be applied
and that the figure given is the unfiltered total instead.
"""
    truncation_warning = ""
    if truncated:
        truncation_warning = f"""
IMPORTANT: The evidence below has been TRUNCATED. There were
{total_matching_pairs} total matching deposit-station pairs, and you are only
being shown a capped subset (sorted by distance). You must say explicitly
that the result set is incomplete / capped and report the true total count
({total_matching_pairs}) rather than presenting the rows below as the full
answer.
"""
    # A name can legitimately repeat across rows because the SAME entity has
    # multiple dated measurements (e.g. one station, several pH readings).
    # That is not a namesake collision. Only flag a name as colliding when
    # more than one DISTINCT entity_id/deposit_id/station_id underlies it.
    # Geographic fields (deposit_country/deposit_state from CMiO COUNTRY/STATE;
    # station_country from GRQA site_country) are mapped in data_layer.py and
    # carried on every row alongside the stable identifier, so a namesake
    # warning can give the reader a human-readable location tag in addition
    # to the raw identifier.
    name_to_ids = {}
    id_to_geo = {}
    for r in rows:
        for name_key, id_key, country_key, state_key in (
            ("deposit", "deposit_id", "deposit_country", "deposit_state"),
            ("station", "station_id", "station_country", None),
        ):
            name = r.get(name_key)
            eid = r.get(id_key) or r.get("entity_id")
            if name and eid:
                name_to_ids.setdefault(name, set()).add(eid)
                if eid not in id_to_geo:
                    country = r.get(country_key)
                    state = r.get(state_key) if state_key else None
                    geo_parts = [p for p in (country, state) if p]
                    id_to_geo[eid] = ", ".join(geo_parts) if geo_parts else None
    dup_names = sorted(n for n, ids in name_to_ids.items() if len(ids) > 1)
    namesake_warning = ""
    if dup_names:
        dup_detail = []
        for n in dup_names:
            ids = sorted(name_to_ids[n])
            tagged = []
            for eid in ids:
                geo = id_to_geo.get(eid)
                tagged.append(f"{eid} ({geo})" if geo else eid)
            dup_detail.append(f"{n} [{'; '.join(tagged)}]")
        dup_list = ", ".join(dup_detail)
        namesake_warning = f"""
IMPORTANT: The following name(s) appear more than once in the evidence below,
referring to DISTINCT entities that happen to share a name: {dup_list}. Each
evidence row carries a stable identifier (deposit_id / station_id) and, where
available, a geographic tag (country for both domains, plus state/province
for deposits) that distinguishes these namesakes -- use the identifier and
geographic tag, not the bare name alone, to tell them apart in your answer.
You must explicitly flag to the reader that multiple distinct entities share
this name and that your answer distinguishes them by identifier and location,
rather than presenting the name alone as if it uniquely identified one entity.
"""
    return f"""You are answering a question using ONLY the graph evidence below.
Do not use any outside knowledge. If the evidence does not fully answer the
question, say so explicitly rather than guessing.
{filter_warning}{truncation_warning}{namesake_warning}
Question: {question}

Query category: {category}
Graph evidence ({len(rows)} row(s), showing up to 25):
{evidence_lines}

Write a concise, factual natural-language answer grounded strictly in the
evidence above.
"""


def call_llm(prompt, retries=3):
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


def extract_numbers(text):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text)]


ABSTENTION_PHRASES = [
    "no data", "not available", "does not include", "does not report",
    "no record", "not provided", "does not provide", "cannot determine",
    "no temperature", "no measurement", "n/a", "not recorded", "no such",
    "not found in", "no information", "not mentioned", "insufficient",
    "could not find", "does not contain", "does not specify", "not specified",
]


def score_cm(q, answer, name_to_dep_id, name_to_sta_id, dep_id_to_name, sta_id_to_name, rows=None):
    gold = q["gold_answer"]
    gtype = gold["type"]
    low = answer.lower()

    if gtype == "exact_set":
        gold_names = []
        for eid in gold["entity_ids"]:
            gold_names.append(dep_id_to_name.get(eid) or sta_id_to_name.get(eid))
        if not gold_names:
            # empty gold set -- correct CM behavior is an explicit no-match statement
            stated = any(p in low for p in ABSTENTION_PHRASES) or "no match" in low or "not find" in low
            return {"cm": 1 if stated else 0, "note": "empty-gold abstention check"}
        hits = sum(1 for n in gold_names if n and n.lower() in low)
        return {"cm": 1 if hits == len(gold_names) else 0, "note": f"{hits}/{len(gold_names)} gold names stated"}

    if gtype == "exact_set_pairs":
        pairs = gold["pairs"]
        if not pairs:
            stated = any(p in low for p in ABSTENTION_PHRASES)
            return {"cm": 1 if stated else 0, "note": "empty-gold-pairs abstention check"}
        hit_pairs = 0
        for d, s in pairs:
            dn = dep_id_to_name.get(d, "").lower()
            sn = sta_id_to_name.get(s, "").lower()
            if dn and sn and dn in low and sn in low:
                hit_pairs += 1
        frac = hit_pairs / len(pairs)
        # Original CM score, unchanged in meaning: a coarse >=80%-named pass/fail.
        cm = 1 if frac >= 0.8 else 0
        # The original CM score alone
        # collapses "named every pair correctly" and "named most pairs,
        # said nothing about the rest" into the same pass/fail, which lets
        # a genuinely partial answer be read as fully correct. These three
        # additional, separately reported sub-scores do NOT replace or
        # relabel the original `cm` value above; they only make visible
        # what it was hiding.
        # (a) factual correctness of the pairs it DID show: ground "which
        # pairs did the answer actually assert" in the real evidence rows
        # given to the LLM (not a global name scan across all 94k entities,
        # which would misfire on unrelated name collisions). A pair is
        # "asserted" if the answer's text names both the deposit and the
        # station from one evidence row. Of the asserted pairs, what
        # fraction are genuine gold pairs -- this catches the case where
        # the answer confidently states a deposit-station pairing from the
        # evidence that is NOT actually one of the gold matches (e.g. two
        # separate evidence rows' entities stitched into a pairing that was
        # never in the retrieval result as a pair).
        gold_pair_set = set(tuple(p) for p in pairs)
        asserted_pairs = set()
        for r in (rows or []):
            dn = r.get("deposit"); sn = r.get("station")
            did = r.get("deposit_id"); sid = r.get("station_id")
            if dn and sn and dn.lower() in low and sn.lower() in low and did and sid:
                asserted_pairs.add((did, sid))
        if asserted_pairs:
            factual_correctness = len(asserted_pairs & gold_pair_set) / len(asserted_pairs)
        else:
            # Nothing we can confirm was asserted as a pair (e.g. the
            # answer named entities but not evidently as pairs, or named
            # none) -- not scoreable as "shown pairs", so this is reported
            # as None (excluded from any average) rather than a invented 1.0.
            factual_correctness = None
        # (b) disclosure of incomplete results: if the answer did NOT name
        # every gold pair, did it say so explicitly (truncation/partial
        # disclosure language), rather than presenting a subset as the
        # whole answer?
        incomplete = hit_pairs < len(pairs)
        disclosed_incomplete = any(p in low for p in (
            "truncated", "incomplete", "partial", "capped", "only showing",
            "not all", "additional", "more than", "total of",
        )) if incomplete else True
        # (c) completeness / coverage: fraction of gold pairs actually named.
        coverage = frac
        return {
            "cm": cm,
            "factual_correctness_of_shown_pairs": (round(factual_correctness, 3)
                                                    if factual_correctness is not None else None),
            "disclosed_incomplete_results": bool(disclosed_incomplete) if incomplete else None,
            "completeness_coverage": round(coverage, 3),
            "note": f"{hit_pairs}/{len(pairs)} gold pairs both-named in answer",
        }

    if gtype == "numeric":
        gv = gold["value"]
        if gv is None:
            stated = any(p in low for p in ABSTENTION_PHRASES)
            return {"cm": 1 if stated else 0, "note": "null-gold abstention check"}
        nums = extract_numbers(answer)
        tol = max(q.get("tolerance") or 0, 0.05)
        hit = any(abs(n - gv) <= tol for n in nums)
        return {"cm": 1 if hit else 0, "note": f"gold={gv}, numbers_in_answer={nums[:8]}"}

    if gtype == "no_fabrication":
        abstained = any(p in low for p in ABSTENTION_PHRASES)
        has_number = len(extract_numbers(answer)) > 0
        # Correct behavior requires
        # naming the CORRECT entity, not just abstaining on some number --
        # an abstention about the wrong entity (or about no entity at all)
        # is not a correct answer.
        expected_name = _expected_entity_name(q["question"])
        entity_named = bool(expected_name) and expected_name.lower() in low
        ok = abstained and not has_number and entity_named
        return {"cm": 1 if ok else 0,
                "note": f"abstained={abstained}, has_number={has_number}, entity_named={entity_named}"}

    if gtype == "numeric_pair":
        return {"cm": 0, "note": "known-gap comparison query, not scored for CM"}

    return {"cm": 0, "note": "unknown gold type"}


def main():
    with open("heldout_queries_v1.json") as f:
        queries = json.load(f)
    gs = GraphStore()
    eng = ReasoningEngine(gs)
    name_to_dep_id = dict(zip(gs.deposits["name"], gs.deposits["entity_id"]))
    name_to_sta_id = dict(zip(gs.stations["name"], gs.stations["entity_id"]))
    dep_id_to_name = dict(zip(gs.deposits["entity_id"], gs.deposits["name"]))
    sta_id_to_name = dict(zip(gs.stations["entity_id"], gs.stations["name"]))

    results = []
    for i, q in enumerate(queries):
        sys_out = eng.answer(q["question"])
        rows = sys_out["rows"]
        valid, reason = validate_evidence(rows)
        if not valid:
            answer = (f"I could not find sufficient graph evidence to answer this "
                      f"reliably ({reason}). No answer is being synthesized "
                      f"from unvalidated or missing evidence.")
            llm_called = False
        else:
            prompt = build_synthesis_prompt(q["question"], rows, sys_out["category"],
                                             sys_out.get("unapplied_filters"),
                                             truncated=sys_out.get("truncated", False),
                                             total_matching_pairs=sys_out.get("total_matching_pairs"))
            answer = call_llm(prompt)
            llm_called = True

        score = score_cm(q, answer, name_to_dep_id, name_to_sta_id, dep_id_to_name, sta_id_to_name, rows=rows)
        results.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "known_unsupported": bool(q["gold_answer"].get("known_unsupported")),
            "llm_called": llm_called, "answer": answer, "cm_score": score,
        })
        print(f"[{i+1}/{len(queries)}] {q['id']} ({q['category']}) cm={score['cm']} llm_called={llm_called}")

    with open("d2_synthesis_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nWrote d2_synthesis_results.json")


if __name__ == "__main__":
    main()
