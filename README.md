# Adaptive Cross-Domain GraphRAG: Mineral Deposits and Global River Water Quality

Code and evaluation materials for the paper's adaptive cross-domain graph-based
retrieval-augmented generation (GraphRAG) system, unifying a critical minerals
deposits inventory with the Global River Water Quality Archive (GRQA).

## Repository layout

```
src/                  Core system implementation
  data_layer.py       Builds the in-memory graph (deposits, stations,
                       measurements, NEAR edges) from the raw source CSVs.
  reasoning_engine.py Query classification and the three reasoning plans
                       (entity, spatial, aggregation, comparison,
                       cross-domain, multi-hop).
  baseline_engine.py  Matched single-hop baseline used for comparison.
  d2_synthesis_audit.py
                       Evidence-grounded LLM answer synthesis and
                       correct-meaning (CM) scoring.
  scorer.py           Exact-match (EM) scoring for the 59-query core
                       benchmark (precision/recall/F1, Wilson 95% CIs).
  scorer_v2.py         EM scoring for the expanded 122-query benchmark,
                       including compound-answer and error-taxonomy scoring.

scripts/              Reproduction entry points
  run_baseline.py               Runs the system and matched baseline.
  run_ablations.py              One-factor ablation study.
  run_latency_benchmark.py      Fixed-benchmark latency measurement.
  run_scaling_benchmark.py      Wide-radius latency stress test.
  build_heldout_v2.py           Builds the expanded 122-query held-out set.
  evidence_validation_ablation.py
                                 Ablates the evidence-validation step.
  llm_only_baseline.py          LLM-only (no retrieval) baseline.
  independent_eval_gold_v4.py   Gold answers for the independent 30-question
                                 evaluation set, computed directly from raw
                                 data without importing the system under test.
  independent_eval_run_v4.py    Runs the system against the independent
                                 evaluation question set.

results/              Final result artifacts referenced in the paper
                       (benchmark scores, ablations, latency/scaling
                       measurements, the independent evaluation's gold
                       answers and system output).
```

## Data

This repository does not include the raw source data. To reproduce:

1. **Mineral deposits**: obtain the Critical Minerals Inventory (CMiO) CSV
   and place it at a path of your choosing.
2. **Water quality**: obtain the Global River Water Quality Archive (GRQA)
   pH export and place it at a path of your choosing (a gzip-compressed
   semicolon-delimited CSV is read directly; no decompression needed).

Point `src/data_layer.py` at your local copies via environment variables
before running anything in `scripts/`:

```bash
export MIN_CSV_PATH=/path/to/minerals.csv
export WATER_CSV_PATH=/path/to/pH_GRQA_all.gz
```

## Running

```bash
cd src
python3 ../scripts/run_baseline.py
python3 ../scripts/run_ablations.py
python3 ../scripts/run_latency_benchmark.py
python3 ../scripts/run_scaling_benchmark.py
python3 scorer.py
python3 scorer_v2.py
```

The independent evaluation (30 questions, authored independently of the
benchmark and development sets, used to test generalization of the
unsupported-question safeguard) can be reproduced with:

```bash
cd src
python3 ../scripts/independent_eval_gold_v4.py
python3 ../scripts/independent_eval_run_v4.py
```

This reproduces `results/independent_eval_gold_v4.json` and
`results/independent_eval_system_output_v4.json`; see the
`supplementary_independent_eval` materials for the per-question scoring
and reproduction notes referenced in the paper.

## Implementation note

The system's intended deployment backend is a Neo4j graph database. All
quantitative results in the paper were produced by the in-memory
pandas/NumPy reimplementation in `src/data_layer.py` and
`src/reasoning_engine.py`, confirmed behaviorally equivalent to the Neo4j
backend on the 49-query core benchmark (see the paper's implementation
section for details).

## Citation

See the paper for the full citation. Please cite the paper if you use this
code or the accompanying evaluation materials.
