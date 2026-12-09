"""
Faithful in-memory port of core/reasoning.py's classify()/plan() logic
(including the word-boundary classifier fix from patch_classifier.py),
executing against GraphStore instead of a Neo4j driver. Same semantics,
same categories, same decomposition -- only the execution backend differs
because no Neo4j server is reachable from this sandbox.

Four known classifier/entity-matching edge cases are handled explicitly,
documented in the paper's Results/Limitations sections:
  1. extract_entity_term() must not strip digits, since digits can be part
     of a name (e.g. "HWY 71" must not become "HWY").
  2. Plain substring entity matching needs an exact-match-first fallback,
     so short names (e.g. "Walton") do not match many unrelated entities.
  3. "how many X are within Y km" must not be misrouted to pH aggregation
     merely because the AGGREGATION_WORDS check ("how many") is evaluated
     before the spatial-count case is considered.
  4. A spatial trigger word ("near", in particular) occurring INSIDE a
     water station's own proper name (a common USGS naming convention,
     e.g. "WASHITA RIVER NEAR CORDELL, OK") is indistinguishable, under a
     keyword-only classifier, from the same word used to express a
     genuine spatial relation between two entities -- which would
     misroute a single-entity lookup/attribute question into the spatial
     plan and return an unrelated set of nearby entity pairs instead.
     This is handled by treating the spatial cue as part of the entity's
     name (falling back to entity lookup) whenever no explicit "within N
     km" radius is present and the term immediately preceding the trigger
     word uniquely and exactly identifies one entity whose full name
     continues past that word.
"""
import difflib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from data_layer import GraphStore


# The entity lookup plan must return the full attribute set, not just
# entity_id/name, for any question explicitly asking for an attribute
# ("what is the primary commodity at X", "what deposit type is Y") --
# the attribute data is always present in the source tables, so it must
# be selected into the returned evidence for downstream synthesis to be
# able to answer an attribute question correctly. These column lists are
# the full, real attribute set each domain's table carries (see
# data_layer.py), not an invented subset.
DEPOSIT_ATTR_COLS = ["entity_id", "name", "deposit_type", "primary_commodity",
                      "secondary_commodity", "country", "state", "lat", "lon"]
STATION_ATTR_COLS = ["entity_id", "name", "country", "lat", "lon"]


class QueryCategory(str, Enum):
    ENTITY = "entity"
    SPATIAL = "spatial"
    AGGREGATION = "aggregation"
    COMPARISON = "comparison"
    CROSS_DOMAIN = "cross_domain"
    MULTI_HOP = "multi_hop"


AGGREGATION_WORDS = {"average", "avg", "mean", "count", "how many", "total",
                      "minimum", "maximum", "min", "max", "sum",
                      # Superlative phrasing ("lowest"/"highest") with no
                      # accompanying "average"/"minimum"/"maximum" keyword
                      # must still be recognized as aggregation language,
                      # rather than falling through to a bare entity-name
                      # search. _aggregation() already computes min_value/
                      # max_value for every query regardless of phrasing, so
                      # this is a pure classification concern with no
                      # retrieval-logic change.
                      "lowest", "highest"}
COMPARISON_WORDS = {"compare", "versus", "vs", "higher than", "lower than",
                     "more than", "less than", "difference between"}
SPATIAL_WORDS = {"near", "nearby", "close to", "within", "around"}
# "which station is closest/nearest to X" carries no "within"/"near"/
# "around" cue at all under the SPATIAL_WORDS list alone, so it must not
# be left unclassified as a spatial question and fall through to a bare
# entity lookup of X with no spatial computation attempted. Treating
# "closest"/"nearest" as their own distinct cue (checked separately from
# SPATIAL_WORDS, since they trigger a nearest-neighbor computation, not a
# within-N-km threshold one) lets classify() route these correctly while
# the execution-layer methods below use wants_nearest() to pick the right
# computation.
NEAREST_WORDS = {"closest", "nearest"}
MEASUREMENT_PARAMS = {"ph", "temperature", "turbidity", "tds", "dissolved oxygen"}

# "less than"/"more than" also appear in COMPARISON_WORDS, so a distance
# threshold phrased as "less than 15 km from X" or "no more than 8 km"
# must not be misrouted entirely to the comparison plan instead of the
# spatial plan. EXPLICIT_COMPARISON_CUES marks the words that signal a
# genuine two-set comparison question ("compare the number of X versus Y")
# as opposed to a single spatial radius described with a comparator word;
# only when none of these is present does a comparator phrase + distance
# unit get reclassified as spatial below.
EXPLICIT_COMPARISON_CUES = {"compare", "versus", "vs", "difference between"}
# The explicit-cue list above catches "compare"/"versus"/"vs"/"difference
# between" but not the equally common "Between X and Y, which has lower/
# higher ..." construction -- a genuine two-set comparison with no literal
# cue word from that list at all, which would otherwise be misrouted to
# MULTI_HOP and answered as an unscoped retrieval with no disclosure, the
# same failure mode EXPLICIT_COMPARISON_CUES is built to prevent, just
# under different wording. The negative lookahead after "between" excludes
# a numeric range ("how many pH measurements fall between 6.0 and 8.0?")
# rather than a two-set comparison ("between Pegmont and Fosterville,
# which deposit..."): checked against the full 122-query benchmark, the
# only two existing queries containing "between" are both numeric-range
# aggregation questions, neither of which matches this pattern.
BETWEEN_COMPARISON_RE = re.compile(
    r"\bbetween\b(?!\s*\d).+?\bwhich\b.*\b(lower|higher|greater|smaller|more|less|better|worse)\b")
DISTANCE_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:km|kilometres?|kilometers?|miles?)\b")


def _keyword_present(text: str, keywords) -> bool:
    return any(re.search(r"\b" + re.escape(k) + r"\b", text) for k in keywords)


@dataclass
class ReasoningPlan:
    category: QueryCategory
    cypher_equivalent: str
    params: Dict[str, Any]


class QueryClassifier:
    def classify(self, question: str) -> QueryCategory:
        q = question.lower()
        has_spatial = _keyword_present(q, SPATIAL_WORDS) or _keyword_present(q, NEAREST_WORDS)
        has_measurement = _keyword_present(q, MEASUREMENT_PARAMS)
        has_aggregation = _keyword_present(q, AGGREGATION_WORDS)
        has_comparison = _keyword_present(q, COMPARISON_WORDS)
        domains = self._mentioned_domains(q)

        # A comparator phrase
        # ("less than"/"more than"/"no more than") immediately qualifying a
        # distance ("15 km", "8 kilometres") is a spatial radius, not a
        # value comparison, even though those same words also trigger
        # COMPARISON_WORDS. Reclassify it as a spatial cue instead, unless
        # the question also carries an explicit two-set comparison cue
        # ("compare"/"versus"/"vs"/"difference between"), which still means
        # a real comparison query even if it happens to mention a distance
        # (e.g. "Compare ... within 10 km versus within 50 km").
        if (has_comparison and DISTANCE_UNIT_RE.search(q)
                and not _keyword_present(q, EXPLICIT_COMPARISON_CUES)
                and not BETWEEN_COMPARISON_RE.search(q)):
            has_comparison = False
            has_spatial = True

        # An explicit two-set comparison cue ("compare"/"versus"/"vs"/
        # "difference between") must be checked BEFORE the
        # has_spatial-and-has_measurement test below, since otherwise a
        # genuine comparison question that also names a location and a
        # measurement parameter together (e.g. "Compare the average pH ...
        # within 25 km of X and Y") would be misrouted to MULTI_HOP instead
        # of COMPARISON, and answered as an ordinary unscoped retrieval
        # with no disclosure at all. Checking the EXPLICIT cue first (not
        # the broader has_comparison, which also fires on "less than"/
        # "more than" value-filter phrasing used legitimately inside
        # ordinary multi-hop/spatial queries) has no effect on any other
        # query: across the full 122-query benchmark, every question
        # containing a comparator word alongside a distance unit carries
        # one of these explicit cues only when it is one of the four
        # existing comparison-category queries, none of which combines a
        # distance unit with a measurement parameter in the first place
        # (verified directly against heldout_queries_v2_full.json).
        if _keyword_present(q, EXPLICIT_COMPARISON_CUES) or BETWEEN_COMPARISON_RE.search(q):
            return QueryCategory.COMPARISON
        if has_spatial and has_measurement:
            return QueryCategory.MULTI_HOP
        if has_comparison:
            return QueryCategory.COMPARISON
        # A spatial cue ("within N km") takes priority over a
        # bare counting word ("how many"/"count") when both are present,
        # since "how many X are within Y km" is a spatial count, not a
        # measurement aggregation. Only route to AGGREGATION on its own
        # when there is no spatial cue at all.
        if has_spatial and len(domains) >= 2:
            return QueryCategory.CROSS_DOMAIN
        if has_spatial:
            return QueryCategory.SPATIAL
        if has_aggregation:
            return QueryCategory.AGGREGATION
        if len(domains) >= 2:
            return QueryCategory.CROSS_DOMAIN
        return QueryCategory.ENTITY

    def _mentioned_domains(self, q: str) -> List[str]:
        domains = []
        if _keyword_present(q, ["mineral", "deposit", "ore", "mine"]):
            domains.append("minerals")
        if _keyword_present(q, ["water", "river", "station", "ph", "turbidity"]):
            domains.append("water")
        return domains

    def extract_causal_language(self, question: str) -> bool:
        """A question asking whether mining activity CAUSED a change in
        nearby water quality cannot be answered from this graph, which
        supports correlational retrieval only -- a traversal over
        NEAR/HAS_MEASUREMENT edges -- with no causal or longitudinal-
        attribution layer at all. Returning the raw matched rows for such
        a question, with nothing marking them as evidence of correlation
        rather than causation, invites exactly the overclaim the
        evidence-validation design elsewhere in this engine exists to
        prevent. This checks for explicit causal-attribution language so
        that case can be flagged the same way an unapplied date/value
        filter is: naming the limitation rather than silently answering as
        if the question had been about simple retrieval. Zero existing
        benchmark query (49, 122, or the 10 known-gap queries) contains
        any of this language, so this check changes no existing result."""
        q = question.lower()
        return bool(re.search(
            r"\b(affect|affects|affected|caused?|causing|due to|because of|"
            r"impact(?:ed|s)?\s+(?:of|on)|influenc(?:e|ed|es)|contribut(?:e|ed|es)"
            r"(?:d)?\s+to)\b", q))

    def extract_numeric_filter(self, question: str) -> Optional[Dict[str, Any]]:
        # The comparator list must cover more than above/below/over/under/
        # greater than/less than -- real, well-formed naturalistic
        # synonyms such as "at least", "no more than", "exceeding",
        # "surpassing", "no less than" must also be recognized and applied
        # rather than silently dropped. "no more than"/"no less
        # than" are listed as their own alternatives (not just "more
        # than"/"less than" with a "no" prefix) so they are matched as a
        # whole phrase: at the position where the literal text begins,
        # only the full multi-word alternative lines up, so this is safe
        # regardless of alternative order within the regex.
        # A distance phrase like "less than 10 km apart" or "no more than
        # 8 km away" reads, to this same regex, exactly like a value
        # filter ("less than 10") -- the comparator and a bare number are
        # right there, and re.search takes the leftmost match regardless
        # of which clause it actually belongs to. A question combining a
        # distance phrase with a separate, later value filter ("... less
        # than 10 km apart where the station has recorded a pH above
        # 8.0") must not silently filter on the distance number instead of
        # the named pH threshold (which would produce a wildly inflated
        # match count, since the distance comparator matches nearly every
        # reading). Skipping any match whose number is
        # immediately followed by a distance unit (km/kilometre/mile) and
        # continuing the search avoids this collision; a pure distance
        # phrase with no actual value filter elsewhere in the question
        # (e.g. "stations less than 15 km from X") then correctly returns
        # None instead of a bogus filter, which the spatial code path
        # never consulted anyway (checked against the full 59/122-query
        # benchmark sets: only two existing queries, both pure spatial
        # lookups with no value filter at all, match this distance-unit
        # pattern, and neither uses num_filter's return value).
        unit_re = re.compile(r"\s*(?:km|kilometres?|kilometers?|miles?)\b")
        m = None
        for cand in re.finditer(r"(above|below|over|under|greater than|less than|more than|"
                                  r"no more than|no less than|at least|exceeding|surpassing)\s+(\d+(\.\d+)?)",
                                  question.lower()):
            if unit_re.match(question.lower()[cand.end(2):]):
                continue
            m = cand
            break
        if not m:
            return None
        # "at least"/"no less than"/"no more than" are inclusive comparators
        # (>=/<=), distinct from the strictly-exclusive "above"/"over"/
        # "exceeding"/"surpassing"/"greater than"/"more than" (>) and
        # "below"/"under"/"less than" (<) already in use. Keeping this
        # distinction (rather than approximating every comparator as
        # strict) avoids a boundary-value undercount for the inclusive
        # phrasings, found while re-measuring this fix.
        strict_gt = {"above", "over", "greater than", "more than", "exceeding", "surpassing"}
        inclusive_gte = {"at least", "no less than"}
        inclusive_lte = {"no more than"}
        phrase = m.group(1)
        if phrase in strict_gt:
            direction = "gt"
        elif phrase in inclusive_gte:
            direction = "gte"
        elif phrase in inclusive_lte:
            direction = "lte"
        else:
            direction = "lt"
        return {"direction": direction, "value": float(m.group(2))}

    def extract_parameter(self, question: str) -> Optional[str]:
        q = question.lower()
        for p in MEASUREMENT_PARAMS:
            if _keyword_present(q, [p]):
                return "pH" if p == "ph" else p
        return None

    def extract_requested_date_filters(self, question: str) -> List[str]:
        """Split
        out of extract_requested_filters() below so this one piece -- date
        mentions this engine never applies -- can also be called from the
        multi-hop plan, which DOES correctly apply any numeric value filter
        a question names (unlike aggregation/comparison), so calling the
        full extract_requested_filters() from multi-hop would wrongly flag
        its own correctly-applied value filters as "unapplied." Only this
        date-only subset is safe to reuse there. Also recognizes common
        relative-date phrasing ("last year", "recently", and similar) in
        addition to an explicit calendar year, since the worked example in
        Section~3.2 ("... recorded in the last year") names exactly this
        shape and the plan does not evaluate it against any date at all.
        """
        q = question.lower()
        filters: List[str] = []
        year_range = re.search(r"between\s+(\d{4})\s+and\s+(\d{4})", q)
        if year_range:
            filters.append(f"date range {year_range.group(1)}-{year_range.group(2)}")
        else:
            single_year = re.search(r"\b(in|since|before|after|during)\s+(\d{4})\b", q)
            if single_year:
                filters.append(f"date filter ('{single_year.group(1)} {single_year.group(2)}')")
            else:
                relative_date = re.search(
                    r"\b(last year|this year|past year|last month|this month|"
                    r"past month|recently|most recent|latest)\b", q)
                if relative_date:
                    filters.append(f"date filter ('{relative_date.group(1)}')")
        return filters

    def extract_requested_filters(self, question: str) -> List[str]:
        """D2 fix (evidence-level filter tagging): the aggregation and
        comparison plans always compute over the FULL matched-parameter
        set -- they have no value-range or date filter at all, a disclosed
        known gap (Section sec:evaldesign) -- regardless of any date or
        value range actually mentioned in the question. Previously, when
        such a question was synthesized, the LLM was handed the unfiltered
        global evidence with no indication that a requested filter had not
        been applied, and (per the D2 audit) confidently restated the
        global figure as though it answered the scoped question. This
        detector only names what was asked for and not applied, so the
        synthesis prompt can say so explicitly; it does not attempt to
        implement the filter itself, which remains future work.
        """
        q = question.lower()
        filters: List[str] = list(self.extract_requested_date_filters(question))
        year_range = re.search(r"between\s+(\d{4})\s+and\s+(\d{4})", q)
        value_range = re.search(r"between\s+(\d+(\.\d+)?)\s+and\s+(\d+(\.\d+)?)\b", q)
        if value_range and not year_range:
            filters.append(f"value range ({value_range.group(1)}-{value_range.group(3)})")
        num_filter = self.extract_numeric_filter(question)
        if num_filter:
            filters.append(f"value filter ({num_filter['direction']} {num_filter['value']})")
        # Two further comparison shapes the comparison plan cannot compute
        # at all (it only ever returns one water-domain pH aggregate): a
        # spatial-threshold comparison naming two distance values (e.g.
        # "within 10 km versus within 50 km"), and a per-domain entity-count
        # comparison naming both domains (e.g. "deposits versus stations").
        # Neither is a date/value sub-filter on one domain's measurements,
        # so the patterns above never catch them; without this check the
        # synthesis prompt carries no warning that the returned aggregate
        # does not address the question at all.
        km_mentions = len(re.findall(r"\d+(\.\d+)?\s*km", q))
        if km_mentions >= 2:
            filters.append("a spatial-threshold comparison (two distance values named)")
        if ("deposit" in q and "station" in q
                and _keyword_present(q, {"versus", " vs", "vs.", "compare"})):
            filters.append("a per-domain entity-count comparison (deposits vs. stations)")
        return filters

    def extract_distance_km(self, question: str, default_km: float = 10.0) -> float:
        # The pattern must not require the number to immediately follow
        # the literal word "within", since other real distance phrasing --
        # "within A 30 km radius", "no more than 15 km from X", "within
        # about 20 KILOMETRES" (spelled out, not abbreviated) -- would
        # otherwise fall back to the 10km default instead of the value
        # actually named in the question. This uses the same
        # number+distance-unit detection DISTANCE_UNIT_RE already uses
        # elsewhere in this classifier for spatial-cue detection, so
        # extraction is no narrower than classification. Every existing
        # "within N km" dev-benchmark template has exactly one such
        # number+unit in the question, so this returns the identical value
        # for all of them.
        m = re.search(r"(\d+(?:\.\d+)?)\s*(km|kilometres?|kilometers?|miles?)\b", question.lower())
        if not m:
            return default_km
        val = float(m.group(1))
        if m.group(2).startswith("mile"):
            val *= 1.60934
        return val

    def wants_count(self, question: str) -> bool:
        # "what is the total number of X" / "number of X" is as much a
        # counting request as "how many X" and must be recognized as such,
        # rather than falling through to the un-counted list branch instead
        # of returning a count. No existing dev-benchmark question relies
        # on wants_count() returning False for "number of" phrasing
        # (checked against the full 59/122-query sets).
        return _keyword_present(question.lower(), {"how many", "count", "number of"})

    def wants_nearest(self, question: str) -> bool:
        return _keyword_present(question.lower(), NEAREST_WORDS)

    def wants_distinct_entity_count(self, question: str) -> Optional[str]:
        """'how many X are within/have ...' is ambiguous between a PAIR
        count and a DISTINCT-ENTITY count; the generic cross_domain/
        aggregation count paths compute only the former by default, which
        is wrong whenever the question explicitly asks for unique/distinct
        deposits or stations (e.g. "how many unique mineral deposits have a
        station within 10 km" must return the distinct-deposit count, 359,
        not the total pair count, 2{,}719). Only triggers on an explicit
        uniqueness word ('unique'/'distinct'/'different'), so it leaves
        every ordinary pair-count question (none of which uses that
        wording) unchanged. Returns 'deposit', 'station', or None
        (ambiguous/not requested)."""
        q = question.lower()
        # [\w-]+ (not \w+): a hyphenated compound token ("water-monitoring")
        # must count as one word of lookahead, not break the repeated-group
        # match entirely -- otherwise "unique water-monitoring stations"
        # would match only "water" before the hyphen breaks the \s+\w+
        # repeat, so "stations" is never actually inspected.
        m = re.search(r"\b(?:unique|distinct|different)\b((?:\s+[\w-]+){0,4})", q)
        if not m:
            return None
        # Look at the few words immediately following the uniqueness word
        # (e.g. "unique mineral DEPOSITS", "distinct water-monitoring
        # STATIONS") to find which domain noun it actually governs, rather
        # than just checking whether either noun appears anywhere in the
        # (possibly two-domain) question at all.
        tail = m.group(1)
        if re.search(r"\b(deposit|deposits|mine|mines|ore)\b", tail):
            return "deposit"
        if re.search(r"\b(station|stations)\b", tail):
            return "station"
        return None

    def extract_entity_term(self, question: str) -> str:
        # Keep alphanumeric tokens together so names with
        # numbers (e.g. "HWY 71") survive reconstruction.
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", question)
        stop = {"what", "is", "the", "are", "near", "show", "me", "find",
                "a", "of", "which", "named", "how", "many", "count",
                # "I" is a capitalized pronoun, not a potential entity-name
                # token -- without this, a question like "If I were
                # investigating water quality around X..." mistakes the
                # standalone "I" for the start of a proper-noun run.
                "i"}
        # English capitalizes the first word of every sentence regardless
        # of whether it is a proper noun. A naive capitalized-word-run
        # heuristic would take that grammatical capital at face value, so a
        # question starting with an ordinary word ("Identify ...",
        # "Starting from ...", "Among ...", "I'd like to ...") would have
        # its real entity name search short-circuited at word one, before
        # ever reaching the actual name later in the sentence. Undo that
        # sentence-initial capitalization before scanning, UNLESS the first
        # word is a genuine multi-letter acronym (all-uppercase, e.g.
        # "HWY") or is immediately followed by another capitalized,
        # non-stopword word -- the one case where a real multi-word proper
        # name does legitimately open the sentence (e.g. "Golden Cross is
        # ...").
        if words:
            w0 = words[0]
            looks_like_real_capital_start = (
                (len(w0) > 1 and w0.isupper())
                or (len(words) > 1 and words[1][0].isupper() and words[1].lower() not in stop
                    and words[1].lower() != "i")
            )
            if w0[0].isupper() and not looks_like_real_capital_start:
                words[0] = w0[0].lower() + w0[1:]
        candidates = [w for w in words if w.lower() not in stop]
        caps_run = []
        for w in words:
            if w.lower() in stop:
                if caps_run:
                    break
                continue
            if w[0].isupper():
                caps_run.append(w)
            elif w[0].isdigit() and caps_run:
                # only keep a digit token if it CONTINUES an already-started
                # name (e.g. "HWY 71"), never as the start of one (so a bare
                # distance number like "25" in "25 km" is not mistaken for
                # part of an entity name)
                caps_run.append(w)
            elif caps_run:
                break
        if caps_run:
            return " ".join(caps_run)
        return candidates[-1] if candidates else question

    def extract_proper_noun_term(self, question: str) -> Optional[str]:
        """Unlike extract_entity_term()
        above, this returns None instead of falling back to the last
        leftover word when no genuine capitalized-name run is found --
        that fallback can land on a bare digit fragment left over from a
        distance/value phrase (e.g. "pH above 8.8" -> "8"), which
        _match_entities()'s contains/token/fuzzy cascade can then coincide
        with exactly one real entity name purely by chance (a station
        whose name happens to contain "8"). Used wherever a false-positive
        entity match would wrongly anchor what should stay a global,
        un-anchored query (multi_hop's global dev-benchmark templates, in
        particular) -- a correct, unambiguous proper-noun run is the only
        acceptable signal there, not "whatever word was left over."""
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", question)
        stop = {"what", "is", "the", "are", "near", "show", "me", "find",
                "a", "of", "which", "named", "how", "many", "count",
                # "I" is a capitalized pronoun, not a potential entity-name
                # token -- without this, a question like "If I were
                # investigating water quality around X..." mistakes the
                # standalone "I" for the start of a proper-noun run.
                "i"}
        if words:
            w0 = words[0]
            looks_like_real_capital_start = (
                (len(w0) > 1 and w0.isupper())
                or (len(words) > 1 and words[1][0].isupper() and words[1].lower() not in stop
                    and words[1].lower() != "i")
            )
            if w0[0].isupper() and not looks_like_real_capital_start:
                words[0] = w0[0].lower() + w0[1:]
        caps_run = []
        for w in words:
            if w.lower() in stop:
                if caps_run:
                    break
                continue
            if w[0].isupper():
                caps_run.append(w)
            elif w[0].isdigit() and caps_run:
                caps_run.append(w)
            elif caps_run:
                break
        return " ".join(caps_run) if caps_run else None


class ReasoningEngine:
    """Executes against the in-memory GraphStore, one hop at a time,
    exactly mirroring what the Cypher in reasoning.py expresses."""

    def __init__(self, store: GraphStore, allow_multi_hop: bool = True,
                 allow_spatial: bool = True, allow_classification: bool = True):
        self.store = store
        self.classifier = QueryClassifier()
        self.allow_multi_hop = allow_multi_hop
        self.allow_spatial = allow_spatial
        self.allow_classification = allow_classification

    def answer(self, question: str) -> Dict[str, Any]:
        # Checked
        # before classification/dispatch, since no existing plan has any
        # causal-analysis capability at all -- a causal-attribution
        # question should never reach a plan that would hand back literal
        # correlational rows framed as though they answered it.
        if self.allow_classification and self.classifier.extract_causal_language(question):
            return {"category": "unsupported", "rows": [],
                    "reason": "causal attribution is outside what this graph's "
                              "retrieval can determine: it supports correlational "
                              "NEAR/HAS_MEASUREMENT traversal only, with no causal "
                              "or longitudinal-analysis layer"}
        category = self.classifier.classify(question) if self.allow_classification else QueryCategory.ENTITY

        if category == QueryCategory.MULTI_HOP and self.allow_multi_hop and self.allow_spatial:
            return self._multi_hop(question)
        if category == QueryCategory.CROSS_DOMAIN and self.allow_spatial:
            return self._cross_domain(question)
        if category == QueryCategory.SPATIAL and self.allow_spatial:
            name_match = self._spatial_cue_entity_match(question)
            if name_match is not None:
                cols = [c for c in DEPOSIT_ATTR_COLS if c in name_match.columns] \
                    if "deposit_type" in name_match.columns else \
                    [c for c in STATION_ATTR_COLS if c in name_match.columns]
                return {"category": "entity", "rows": name_match[cols].to_dict("records")}
            return self._spatial(question)
        if category == QueryCategory.AGGREGATION:
            return self._aggregation(question)
        if category == QueryCategory.COMPARISON:
            return self._comparison(question)
        return self._entity(question)

    # -- A bare spatial word can be part of an entity's own
    # name rather than a real spatial relation cue -----------------------

    def _full_name_entity_match(self, question: str):
        """Return the single entity row whose complete name appears,
        verbatim (case/whitespace-insensitive), somewhere in the
        question's own text -- when exactly one entity, across both
        domains, qualifies. This recovers a real class of truncation bug
        in extract_entity_term(): its capitalized-word-run heuristic
        stops at the first lowercase connector word that is not itself a
        name boundary, losing whatever comes after it. Two concrete
        cases: a bare
        lowercase "at"/"ab" inside a station's own name ("BEAVER RUN AT
        PAULTON, PA", "... AB FERTILITY, PA") truncates the search term
        to just "Beaver Run"/"Unnamed Tributary", which then matches
        either the wrong station (an unrelated, shorter "Beaver Run"
        exists) or far too many (199 other "Unnamed Tributary..."
        stations); and a spatial trigger word such as "near" embedded in
        a station's name ("WASHITA RIVER NEAR CORDELL, OK") is dropped as
        a stopword entirely, which (combined with the classifier routing
        on that same word) misroutes the whole question to the spatial
        plan instead of resolving the named station at all. Checking
        full-name containment first, before the truncated-term cascade in
        _match_entities(), fixes both: the complete name is unambiguous
        even though the truncated term is not. Returns None when no
        entity's full name appears verbatim, or when more than one does
        (a genuine name-collision case correctly left to the existing
        cascade rather than guessed at here)."""
        norm_q = re.sub(r"\s+", " ", question.lower())
        matched_names: List[str] = []
        matched_rows = []
        for df in (self.store.deposits, self.store.stations):
            norm_names = df["name"].str.lower().str.replace(r"\s+", " ", regex=True)
            # Two-stage filter for performance: a cheap plain-substring pass
            # (fast, no regex compilation) over the whole table first, then
            # a precise word-boundary regex check -- which rejects a short,
            # degenerate name (e.g. a station literally named "RIVE")
            # spuriously "matching" merely because its letters occur inside
            # a longer word in the question (here, "river") -- only on the
            # small candidate set that survives the first pass.
            plain_mask = norm_names.apply(lambda n: isinstance(n, str) and len(n) > 2 and n in norm_q)
            candidates = df[plain_mask]
            if len(candidates) == 0:
                continue
            for idx, n in zip(candidates.index, norm_names[plain_mask]):
                if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", norm_q):
                    matched_names.append(n)
                    matched_rows.append(df.loc[[idx]])
        if not matched_rows:
            return None
        # When a shorter entity name is itself a strict substring of a
        # longer one that also matched (e.g. "Beaver Run" vs. "Beaver Run
        # at Paulton, PA"), the longer, more specific name is the real
        # referent; drop the shorter one rather than treating this as an
        # ambiguous collision.
        keep = [i for i, n in enumerate(matched_names)
                if not any(j != i and n in other for j, other in enumerate(matched_names))]
        if len(keep) == 1:
            return matched_rows[keep[0]]
        return None

    def _spatial_cue_entity_match(self, question: str):
        """Return the single matching entity row when the question's sole
        spatial trigger is a word that is itself part of one uniquely
        identified entity's proper name, not an actual spatial relation
        between two entities; returns None otherwise. An explicit
        "within N km" radius, in any of its naturalistic phrasings
        ("less than 15 km from", "no more than 8 km away from", "within a
        30 kilometre radius of", "12 km or so"), always means a genuine
        spatial query and short-circuits this check -- reusing
        DISTANCE_UNIT_RE (the same naturalistic distance-phrase detection
        used elsewhere in this classifier) rather than a single literal
        phrase, so this guard is not narrower than the classifier's own
        spatial-cue detection. The underlying full-name match itself is
        handled by _full_name_entity_match().

        A nearest-neighbor question ("which station is closest to X") is
        ALSO a genuine spatial relation with no "within N km" distance
        unit in it at all -- that absence is simply how a nearest-neighbor
        question is phrased, not a sign that the spatial word is part of
        X's own name. Without this check, every such question would be
        wrongly short-circuited to a bare entity lookup of X before
        _spatial()'s (or _cross_domain()'s) nearest-neighbor handling ever
        ran."""
        if DISTANCE_UNIT_RE.search(question.lower()) or self.classifier.wants_nearest(question):
            return None
        return self._full_name_entity_match(question)

    # -- Exact-match-first entity lookup ----------------------

    def _match_entities(self, df, term_lower: str):
        exact = df[df["name"].str.lower() == term_lower]
        if len(exact) > 0:
            return exact
        contains = df[df["name"].str.lower().str.contains(term_lower, na=False, regex=False)]
        if len(contains) > 0:
            return contains
        # Token-based fallback: the regex-based term extraction rejoins
        # words with plain spaces, so it cannot reproduce a name's exact
        # original punctuation (hyphens, commas, "@"). Fall back to
        # requiring every non-trivial token of the term to appear
        # somewhere in the candidate name, regardless of separators.
        tokens = [t for t in term_lower.split() if len(t) > 1]
        lname = df["name"].str.lower()
        if tokens:
            mask = pd.Series(True, index=df.index)
            for t in tokens:
                mask &= lname.str.contains(t, na=False, regex=False)
            token_matches = df[mask]
            if len(token_matches) > 0:
                return token_matches
        # Fuzzy fallback: when no exact, substring, or token match is found,
        # allow tolerance for a single-character typo or transposition
        # (e.g. "Cumbelrand" for "Cumberland"), a disclosed limitation
        # documented under adversarial-query robustness in the paper.
        # A high similarity cutoff (0.85) is used deliberately so this only
        # catches near-identical names -- a typo of the intended name -- and
        # does not turn into a loose, ambiguity-introducing guess for
        # genuinely different or unrelated names.
        candidate_names = [n for n in lname.tolist() if isinstance(n, str)]
        close = difflib.get_close_matches(term_lower, candidate_names, n=3, cutoff=0.85)
        if close:
            return df[lname.isin(close)]
        return df.iloc[0:0]

    def _entity(self, question: str) -> Dict[str, Any]:
        term = self.classifier.extract_entity_term(question).lower()
        domains = self.classifier._mentioned_domains(question.lower())
        search_minerals = ("water" not in domains) or ("minerals" in domains and len(domains) == 1)
        search_water = ("minerals" not in domains) or ("water" in domains and len(domains) == 1)
        # Domain-scoped lookup: "the deposit named X" / "the water station
        # named X" should search only that domain rather than falling back
        # to substring matches in the OTHER domain when no exact hit exists
        # there (otherwise a name like "Walton" pulls in 20 unrelated
        # water stations).
        if len(domains) == 1:
            search_minerals = domains[0] == "minerals"
            search_water = domains[0] == "water"
        else:
            search_minerals = True
            search_water = True
        dep = self._match_entities(self.store.deposits, term) if search_minerals else self.store.deposits.iloc[0:0]
        sta = self._match_entities(self.store.stations, term) if search_water else self.store.stations.iloc[0:0]
        # Return each domain's full real
        # attribute set (DEPOSIT_ATTR_COLS/STATION_ATTR_COLS), not just
        # entity_id/name, so attribute questions (commodity, deposit type,
        # country/state, coordinates) can actually be answered from the
        # retrieved evidence. Concatenating frames with different columns
        # is intentional here: a deposit row gets its mineral-only fields,
        # a station row gets NaN there and its own water-only fields.
        rows = pd.concat([dep[DEPOSIT_ATTR_COLS], sta[STATION_ATTR_COLS]], ignore_index=True)

        # The full-verbatim-name match is consulted only
        # as a RESCUE, after the standard cascade above, not in place of it.
        # The standard cascade's contains/token/fuzzy fallbacks already
        # correctly resolve many truncated-term cases on their own (e.g. a
        # hyphenated name split across two capitalized words still matches
        # via the token fallback); pre-empting them unconditionally would
        # trade a correct token-fallback resolution for a wrong, shorter
        # full-text match. The rescue is
        # applied only when the standard cascade's own result is empty, is
        # ambiguous (more than one row) while the full-name match is not, or
        # is a single row whose name is a strict, shorter prefix/substring of
        # the one the full-name match found -- the precise shape of the
        # truncation bug this fix targets.
        full_match = self._full_name_entity_match(question)
        if full_match is not None and len(full_match) == 1:
            full_name = full_match.iloc[0]["name"].lower()
            use_rescue = False
            if len(rows) == 0:
                use_rescue = True
            elif len(rows) > 1:
                use_rescue = True
            elif len(rows) == 1 and rows.iloc[0]["name"].lower() != full_name \
                    and rows.iloc[0]["name"].lower() in full_name:
                use_rescue = True
            if use_rescue:
                cols = DEPOSIT_ATTR_COLS if "deposit_type" in full_match.columns else STATION_ATTR_COLS
                rows = full_match[cols]

        return {"category": "entity", "rows": rows.to_dict("records")}

    def _spatial(self, question: str) -> Dict[str, Any]:
        km = self.classifier.extract_distance_km(question)
        term = self.classifier.extract_entity_term(question).lower()
        dep_match = self._match_entities(self.store.deposits, term)
        if len(dep_match) == 1:
            di = self.store._dep_idx[dep_match.iloc[0]["entity_id"]]
            if self.classifier.wants_nearest(question):
                # "closest"/"nearest"
                # asks for the single nearest station, a global argmin --
                # not a within-N-km threshold list (which, worse, used the
                # 10km default radius and could come back empty even when
                # a real nearest station exists just beyond it).
                s = int(np.argmin(self.store.dist_km[di, :]))
                return {"category": "spatial", "nearest": True, "rows": [{
                    "station": self.store.stations["name"].iloc[s],
                    "entity_id": self.store.stations["entity_id"].iloc[s],
                    "distance_km": float(self.store.dist_km[di, s])}]}
            close = np.nonzero(self.store.dist_km[di, :] <= km)[0]
            rows = [{"station": self.store.stations["name"].iloc[s],
                     "entity_id": self.store.stations["entity_id"].iloc[s],
                     "distance_km": float(self.store.dist_km[di, s])} for s in close]
            if self.classifier.wants_count(question):
                return {"category": "spatial", "rows": [{"count": len(rows)}], "km": km}
            return {"category": "spatial", "rows": rows, "km": km}
        # fall back: generic pairwise scan (named entity not uniquely resolved)
        mask = self.store.dist_km <= km
        di, si = np.nonzero(mask)
        rows = [{"deposit": self.store.deposits["name"].iloc[d],
                 "station": self.store.stations["name"].iloc[s],
                 "distance_km": float(self.store.dist_km[d, s])}
                for d, s in zip(di[:5000], si[:5000])]
        if self.classifier.wants_count(question):
            return {"category": "spatial", "rows": [{"count": len(rows)}], "km": km}
        return {"category": "spatial", "rows": rows, "km": km}

    def _aggregation(self, question: str) -> Dict[str, Any]:
        # "how many distinct/unique water-monitoring stations are in the
        # dataset" must be answered with the distinct STATION count
        # (92,451), not the pH MEASUREMENT-ROW count (3,072,536 retained
        # readings) -- a plan that always counts measurement rows
        # regardless of what noun "how many" actually governs would answer
        # it wrong. Only
        # triggers on an explicit uniqueness word, naming only ONE domain's
        # entity noun with no measurement-parameter word in the question,
        # so every existing "how many pH measurements/readings..." dev
        # question (which never uses "unique"/"distinct" wording) is
        # unaffected.
        distinct = self.classifier.wants_distinct_entity_count(question)
        if distinct and not self.classifier.extract_parameter(question):
            if distinct == "station":
                return {"category": "aggregation",
                        "rows": [{"count": int(len(self.store.stations))}],
                        "note": "distinct water-monitoring stations in the integrated dataset"}
            return {"category": "aggregation",
                    "rows": [{"count": int(len(self.store.deposits))}],
                    "note": "distinct mineral deposits in the integrated dataset"}
        param = self.classifier.extract_parameter(question)
        m = self.store.measurements
        if param:
            m = m[m["parameter"] == param]
        # This plan has no value-range or date filter (disclosed known gap,
        # Section sec:evaldesign): it always aggregates the full matched set.
        # Tag any date/range language the question mentions but this plan
        # did not apply, so the synthesis layer can disclose the mismatch
        # instead of silently presenting the global figure as scoped.
        unapplied = self.classifier.extract_requested_filters(question)
        out: Dict[str, Any] = {"category": "aggregation", "rows": []}
        if unapplied:
            out["unapplied_filters"] = unapplied
        if len(m) == 0:
            return out
        out["rows"] = [{
            "count": int(len(m)), "avg_value": float(m["value"].mean()),
            "min_value": float(m["value"].min()), "max_value": float(m["value"].max())}]
        return out

    def _comparison(self, question: str) -> Dict[str, Any]:
        param = self.classifier.extract_parameter(question)
        m = self.store.measurements
        if param:
            m = m[m["parameter"] == param]
        # Same disclosed gap as _aggregation: this plan groups only by
        # domain and has no value- or time-based sub-filter, so tag any
        # such language the question mentions but this plan did not apply.
        unapplied = self.classifier.extract_requested_filters(question)
        # A single proximity threshold named alongside a measurement
        # parameter (e.g. "Compare the average pH ... within 25 km of X
        # and Y") signals a per-location comparison this plan cannot
        # compute -- it never applies any spatial restriction at all, only
        # a water-domain-wide aggregate. Checked only here, not folded into
        # the shared detector above: an ordinary multi-hop/spatial query
        # legitimately combines exactly one distance phrase with one
        # measurement parameter, so this check must not run there (it
        # doesn't; the multi-hop plan only calls the date-only subset of
        # that detector, never this one). The >=2-distance shape (e.g.
        # "within 10 km versus within 50 km") is already caught above as a
        # spatial-threshold comparison, so this only adds a new flag for
        # the one-distance shape that would otherwise go undisclosed.
        km_mentions = len(re.findall(r"\d+(?:\.\d+)?\s*km", question.lower()))
        if param and km_mentions == 1:
            unapplied = unapplied + [
                "a per-location comparison (a proximity threshold and "
                "measurement named, but this plan returns one domain-wide "
                "aggregate, not a per-location breakdown)"]
        out: Dict[str, Any] = {"category": "comparison", "rows": []}
        if unapplied:
            out["unapplied_filters"] = unapplied
        if len(m) == 0:
            return out
        out["rows"] = [{"domain": "water", "avg_value": float(m["value"].mean()), "n": int(len(m))}]
        return out

    def _cross_domain(self, question: str) -> Dict[str, Any]:
        km = self.classifier.extract_distance_km(question)
        term = self.classifier.extract_entity_term(question).lower()
        # named-entity cross-domain count/list (e.g. "within 25 km of X").
        # Disambiguation must not check whether "station" appears before
        # the name in the raw question text: that misfires whenever the
        # question contains the plural "stations" (since "station" is a
        # substring of "stations"), always falling through to the generic
        # all-pairs branch. Deciding purely from which domain the extracted
        # term uniquely resolves to is simpler and correct for the actual
        # query shapes used here.
        dep_match = self._match_entities(self.store.deposits, term)
        sta_match = self._match_entities(self.store.stations, term)
        # An exact name match in one domain must not be treated
        # as equally ambiguous with a same-count but lower-quality
        # (substring/token/fuzzy) match in the other domain. "Ann Mason"
        # names exactly one deposit, but the water domain's token-based
        # fallback also happens to match an unrelated station whose name
        # separately contains "ann" (in "VANNTOWN") and "mason" (in "MASON
        # RD"). Both domains previously looked equally resolved -- one
        # match each -- even though only one of them was an actual exact
        # match. Checking exact matches first, independent of the
        # fallback cascade, resolves this without touching the
        # "station"/"stations" substring logic already fixed above.
        dep_exact = self.store.deposits[self.store.deposits["name"].str.lower() == term]
        sta_exact = self.store.stations[self.store.stations["name"].str.lower() == term]
        if len(dep_exact) == 1 and len(sta_exact) == 0:
            dep_match, sta_match = dep_exact, self.store.stations.iloc[0:0]
        elif len(sta_exact) == 1 and len(dep_exact) == 0:
            sta_match, dep_match = sta_exact, self.store.deposits.iloc[0:0]
        if len(dep_match) == 1 and len(sta_match) != 1:
            di = self.store._dep_idx[dep_match.iloc[0]["entity_id"]]
            if self.classifier.wants_nearest(question):
                s = int(np.argmin(self.store.dist_km[di, :]))
                return {"category": "cross_domain", "nearest": True, "rows": [{
                    "entity_id": self.store.stations["entity_id"].iloc[s],
                    "station": self.store.stations["name"].iloc[s],
                    "distance_km": float(self.store.dist_km[di, s])}]}
            close = np.nonzero(self.store.dist_km[di, :] <= km)[0]
            if self.classifier.wants_count(question):
                return {"category": "cross_domain", "rows": [{"count": int(len(close))}], "km": km}
            rows = [{"entity_id": self.store.stations["entity_id"].iloc[s],
                     "station": self.store.stations["name"].iloc[s],
                     "distance_km": float(self.store.dist_km[di, s])} for s in close]
            return {"category": "cross_domain", "rows": rows, "km": km}
        if len(sta_match) == 1:
            si = self.store._sta_idx[sta_match.iloc[0]["entity_id"]]
            if self.classifier.wants_nearest(question):
                d = int(np.argmin(self.store.dist_km[:, si]))
                return {"category": "cross_domain", "nearest": True, "rows": [{
                    "entity_id": self.store.deposits["entity_id"].iloc[d],
                    "deposit": self.store.deposits["name"].iloc[d],
                    "distance_km": float(self.store.dist_km[d, si])}]}
            close = np.nonzero(self.store.dist_km[:, si] <= km)[0]
            if self.classifier.wants_count(question):
                return {"category": "cross_domain", "rows": [{"count": int(len(close))}], "km": km}
            rows = [{"entity_id": self.store.deposits["entity_id"].iloc[d],
                     "deposit": self.store.deposits["name"].iloc[d],
                     "distance_km": float(self.store.dist_km[d, si])} for d in close]
            return {"category": "cross_domain", "rows": rows, "km": km}
        # generic (no single named entity resolved): all-pairs count/list.
        # Identifier-based output: "deposit_id"/
        # "station_id" are the dataset's own stable identifiers, carried
        # alongside the human-readable name so colliding names (Section
        # sec:evaldesign) can still be told apart downstream.
        mask = self.store.dist_km <= km
        if self.classifier.wants_count(question):
            distinct = self.classifier.wants_distinct_entity_count(question)
            if distinct == "deposit":
                return {"category": "cross_domain",
                        "rows": [{"count": int((mask.any(axis=1)).sum())}], "km": km,
                        "note": "distinct deposits with >=1 matching station"}
            if distinct == "station":
                return {"category": "cross_domain",
                        "rows": [{"count": int((mask.any(axis=0)).sum())}], "km": km,
                        "note": "distinct stations with >=1 matching deposit"}
            return {"category": "cross_domain", "rows": [{"count": int(mask.sum())}], "km": km}
        di, si = np.nonzero(mask)
        TOP_N = 25
        full_order = np.argsort(self.store.dist_km[di, si])
        order = full_order[:TOP_N]
        rows = [{"deposit_id": self.store.deposits["entity_id"].iloc[di[i]],
                 "station_id": self.store.stations["entity_id"].iloc[si[i]],
                 "deposit": self.store.deposits["name"].iloc[di[i]],
                 "station": self.store.stations["name"].iloc[si[i]],
                 "deposit_country": self.store.deposits["country"].iloc[di[i]],
                 "deposit_state": self.store.deposits["state"].iloc[di[i]],
                 "station_country": self.store.stations["country"].iloc[si[i]],
                 "distance_km": float(self.store.dist_km[di[i], si[i]])}
                for i in order]
        out = {"category": "cross_domain", "rows": rows, "km": km}
        if len(full_order) > TOP_N:
            # Truncation disclosure: do not
            # silently present a capped top-N list as an exhaustive answer.
            out["truncated"] = True
            out["total_matching_pairs"] = int(len(full_order))
        return out

    def _multi_hop(self, question: str) -> Dict[str, Any]:
        # Vectorized replacement for the original per-pair Python loop +
        # inner .iterrows() (C3, Section sec:costscaling): that loop's cost
        # scaled linearly with the matched deposit-station pair count
        # (~1.44ms/pair measured), because every pair repeated a Python-level
        # dict lookup, a fresh boolean filter on that station's measurement
        # slice, and a row-by-row .iterrows() append. This version computes
        # the exact same result -- one output row per (deposit, station,
        # qualifying measurement) triple, in the same distance-sorted order
        # -- as a single pandas merge over all candidate pairs at once,
        # filtering the measurement table by parameter/value once up front
        # instead of once per pair.
        km = self.classifier.extract_distance_km(question)
        param = self.classifier.extract_parameter(question) or "pH"
        num_filter = self.classifier.extract_numeric_filter(question)
        # Unlike the aggregation/comparison plans, this plan DOES apply any
        # named numeric value filter correctly (see num_filter handling
        # below), so it only needs the date-only subset of the
        # unapplied-filter detector -- a date range or single year this
        # plan never evaluates against the returned measurement dates at
        # all. Without this, a question combining a spatial threshold and a
        # date ("... recorded in the last year", "... between 2012 and
        # 2018") would be answered as an ordinary, fully scoped-looking
        # retrieval with no disclosure that the date was silently dropped.
        unapplied_dates = self.classifier.extract_requested_date_filters(question)

        # This plan must not ALWAYS traverse the full global distance
        # matrix with no attempt to anchor to a single named deposit or
        # station -- that would be correct for the development benchmark's
        # "multi_hop"/"cross_domain_filtering" templates, which are
        # themselves global ("which deposits ... have pH below X", naming
        # no single entity), but wrong for a question that DOES name one
        # specific deposit/station plus a distance plus a value threshold
        # together (e.g. "among stations within 25 km of Fosterville, which
        # have pH below 6.5"). Reuses the identical exact-match-priority
        # entity resolution _cross_domain() already uses for the no-filter
        # case, so a term that resolves to exactly one deposit or station
        # restricts the pair search to just that entity's rows; a term that
        # resolves to none or to more than one (including every genuinely
        # global dev-benchmark question, which never names a specific
        # entity at all) leaves the full global matrix untouched, so no
        # existing passing case regresses.
        proper_term = self.classifier.extract_proper_noun_term(question)
        dep_match = self.store.deposits.iloc[0:0]
        sta_match = self.store.stations.iloc[0:0]
        if proper_term is not None:
            term = proper_term.lower()
            dep_match = self._match_entities(self.store.deposits, term)
            sta_match = self._match_entities(self.store.stations, term)
            dep_exact = self.store.deposits[self.store.deposits["name"].str.lower() == term]
            sta_exact = self.store.stations[self.store.stations["name"].str.lower() == term]
            if len(dep_exact) == 1 and len(sta_exact) == 0:
                dep_match, sta_match = dep_exact, self.store.stations.iloc[0:0]
            elif len(sta_exact) == 1 and len(dep_exact) == 0:
                sta_match, dep_match = sta_exact, self.store.deposits.iloc[0:0]

        mask = self.store.dist_km <= km
        if len(dep_match) == 1 and len(sta_match) != 1:
            di_anchor = self.store._dep_idx[dep_match.iloc[0]["entity_id"]]
            row_mask = np.zeros_like(mask)
            row_mask[di_anchor, :] = mask[di_anchor, :]
            mask = row_mask
        elif len(sta_match) == 1:
            si_anchor = self.store._sta_idx[sta_match.iloc[0]["entity_id"]]
            col_mask = np.zeros_like(mask)
            col_mask[:, si_anchor] = mask[:, si_anchor]
            mask = col_mask
        di, si = np.nonzero(mask)
        if len(di) == 0:
            empty_out = {"category": "multi_hop", "rows": [], "km": km}
            if unapplied_dates:
                empty_out["unapplied_filters"] = unapplied_dates
            return empty_out

        stations = self.store.stations
        deposits = self.store.deposits

        # Identifier-based pair output: name-only rows cannot distinguish
        # which physical deposit instance actually matched when two
        # geographically distinct deposits share an exact name (43 of
        # 1,652 deposits, Section sec:evaldesign), so neither the scorer
        # nor a user reading the final answer could tell two same-named
        # deposits apart from name alone. "deposit_id"/"station_id" below are
        # the dataset's own stable identifiers (DEPOSIT_UID / site_id,
        # namespaced per domain), carried alongside the human-readable
        # name rather than replacing it.
        pairs = pd.DataFrame({
            "d_idx": di,
            "deposit_id": deposits["entity_id"].values[di],
            "station_id": stations["id"].values[si],          # RAW site_id: merge key into measurements (unchanged)
            "station_entity_id": stations["entity_id"].values[si],  # stable, namespaced id for output
            "deposit": deposits["name"].values[di],
            "station": stations["name"].values[si],
            "deposit_country": deposits["country"].values[di],
            "deposit_state": deposits["state"].values[di],
            "station_country": stations["country"].values[si],
            "distance_km": self.store.dist_km[di, si],
        })

        meas = self.store.measurements
        meas = meas[meas["parameter"] == param]
        if num_filter:
            d = num_filter["direction"]
            if d == "gt":
                meas = meas[meas["value"] > num_filter["value"]]
            elif d == "gte":
                meas = meas[meas["value"] >= num_filter["value"]]
            elif d == "lte":
                meas = meas[meas["value"] <= num_filter["value"]]
            else:
                meas = meas[meas["value"] < num_filter["value"]]
        if len(meas) == 0:
            empty_out = {"category": "multi_hop", "rows": [], "km": km}
            if unapplied_dates:
                empty_out["unapplied_filters"] = unapplied_dates
            return empty_out

        merged_full = pairs.merge(meas[["station_id", "value", "date"]], on="station_id", how="inner")
        merged_full = merged_full.sort_values("distance_km", kind="mergesort")
        TOP_N = 5000
        merged = merged_full.head(TOP_N)
        merged["parameter"] = param
        rows = merged[["deposit_id", "station_entity_id", "deposit", "station", "parameter",
                        "deposit_country", "deposit_state", "station_country",
                        "value", "date", "distance_km"]].rename(
            columns={"station_entity_id": "station_id"}).to_dict("records")
        for r in rows:
            r["value"] = float(r["value"])
            r["distance_km"] = float(r["distance_km"])
        out = {"category": "multi_hop", "rows": rows, "km": km}
        if len(merged_full) > TOP_N:
            # Truncation disclosure: flag
            # when the result set was capped rather than exhaustive.
            #
            # merged_full has one row per qualifying (deposit, station,
            # measurement date) triple, not one row per (deposit, station)
            # pair -- a station with several dated readings past the
            # threshold contributes one row per date against the same
            # nearby deposit. Reporting len(merged_full) under the name
            # "total_matching_pairs" would overstate the true pair count by
            # roughly the average number of qualifying readings per pair
            # (one benchmark query has 49,111 such rows against only 929
            # distinct (deposit, station) pairs). total_matching_pairs is
            # therefore the deduplicated pair count, matching both its
            # name and the synthesis prompt's literal claim (Section
            # sec:methods); total_matching_rows separately discloses the
            # underlying row count for anyone who needs it.
            out["truncated"] = True
            distinct_pairs = merged_full.drop_duplicates(subset=["deposit_id", "station_entity_id"])
            out["total_matching_pairs"] = int(len(distinct_pairs))
            out["total_matching_rows"] = int(len(merged_full))
        if unapplied_dates:
            out["unapplied_filters"] = unapplied_dates
        return out
