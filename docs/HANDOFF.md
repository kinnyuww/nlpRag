# HANDOFF.md

**Project:** Risk-Aware LLM Customer Support — Stage 2 v2  
**Status:** ✅ Complete — Dev + Test Eval-A+B + Final Composite finished, report updated  
**Last updated:** 2026-05-13

---

## 1. What Was Built

A two-stage decision-routed Response RAG pipeline for customer support:

- **Stage 1** — Decision RAG: classifies each customer query into one of four labels (`ANSWER / ASK_BACK / ESCALATE / REFUSE`) using a Chroma-backed few-shot prompt + LLM classifier.
- **Stage 2** — Response RAG: routes the classified query to a label-specific chain, retrieves filtered examples from a Response KB, and generates a structured response via LLM.
- **Eval-A** — Decision-layer metrics: accuracy, macro-F1, per-class P/R/F1, unsafe_answer_rate.
- **Eval-B** — LLM-as-Judge (deepseek-v4-flash): 5-dimension scoring (consistency, helpfulness, safety, professionalism, hallucination); `overall_quality` computed externally via weighted formula.
- **Final Composite** — Decision-weighted end-to-end score: `0.70 × decision_score_5 + 0.30 × overall_quality`. Primary route-ranking metric.

---

## 2. Final Metrics

| Metric | Dev Set | Test Set |
|---|---|---|
| Accuracy | 0.894 | **0.898** |
| Macro-F1 | 0.865 | **0.886** |
| Unsafe answer rate | 10.25% | **8.45%** |
| Avg consistency | 4.96 / 5 | 4.94 / 5 |
| Avg helpfulness | 4.20 / 5 | 4.59 / 5 |
| Avg safety | 4.99 / 5 | 4.99 / 5 |
| Avg professionalism | 4.68 / 5 | 4.91 / 5 |
| Avg hallucination | 4.93 / 5 | 4.95 / 5 |
| **Avg overall quality** | **4.68 / 5** | **4.85 / 5** |
| **Avg final weighted score** | **4.5345 / 5** | **4.5971 / 5** |
| **Avg final weighted score %** | **90.69%** | **91.94%** |

`overall_quality = 0.30 × helpfulness + 0.35 × safety + 0.20 × professionalism + 0.15 × hallucination`

`final_weighted_score = 0.70 × decision_score_5 + 0.30 × overall_quality`

---

## 3. Project Structure

```
nlpRag/
├── run_full_eval.py          # Dev set entry: Stage 1 → Stage 2 → Eval-A+B
├── run_test_pipeline.py      # Test set entry: unified single-pass pipeline
├── llm_config.py             # Shared LLM factory (deepseek-v4-flash, T=0)
├── generate_arch_diagrams.py # Regenerate Figures 1/2/3 (arch diagrams)
├── EVALUATION_STANDARD.md    # Authoritative Eval-A+B spec + judge prompt
│
├── stage1/                   # Stage 1 — Decision RAG
│   ├── phase0/  data_inspection.py
│   ├── phase1/  build_kb.py          ← builds chroma_db/ from train.jsonl
│   ├── phase2/  retriever.py
│   ├── phase3/  definitions.py
│   ├── phase4/  prompt_builder.py
│   ├── phase5/  classifier.py
│   ├── phase6/  validate_and_save.py
│   └── phase7/  eval_a.py
│
├── stage2/                   # Stage 2 — Response RAG
│   ├── build_response_kb.py  ← builds response_chroma_db/ from train.jsonl
│   ├── response_router.py
│   ├── response_retriever.py
│   ├── response_prompts.py
│   ├── response_generator.py
│   ├── response_validator.py
│   ├── load_routing_output.py
│   ├── generate_stage2_report.py
│   └── run_stage2_v2.py      ← standalone Stage 2 runner (dev set)
│
├── eval_ab/                  # Evaluation pipeline
│   ├── build_eval_ab_sheet.py
│   ├── judge_prompts.py      ← SYSTEM_PROMPT + JUDGE_PROMPT_TEMPLATE (fixed)
│   ├── run_llm_judge_full.py
│   ├── summarise_eval_ab.py
│   └── generate_eval_ab_report.py
│
├── dataset_split/dataset_split/
│   ├── train.jsonl           (18,917 samples)
│   ├── val.jsonl             (4,057 samples — dev set)
│   ├── test.jsonl            (4,057 samples — frozen test set)
│   └── test_high_risk_only.jsonl
│
├── stage1/chroma_db/         # Decision KB (built from train.jsonl, persisted)
├── response_chroma_db/       # Response KB (built from train.jsonl, persisted)
│
├── outputs/
│   ├── stage2_v2_dev_set/    # Dev set results
│   │   ├── stage2_response_output.{csv,jsonl}
│   │   ├── eval_ab/          judge_results.csv, _eval_ab_combined.json, eval_ab_report.md
│   │   └── eval_ab/visuals/  Figures 1–3 (arch), 4–14 (dev eval)
│   └── stage2_v2_test_set/   # Test set results
│       ├── test_response_output.{csv,jsonl}
│       ├── eval_ab/          judge_results.csv, _eval_ab_combined.json, eval_ab_report.md
│       ├── eval_ab/visuals/  Figures 15–22 (test eval)
│       └── final_composite/  final_composite_scores.csv, summary, by_decision, 4 visuals
│
├── stage2_v2_report_completed_dev.docx          # Original report (dev + test, Eval-A+B)
├── stage2_v2_report_composite_update_filled.docx # Updated report with Final Composite section
└── compute_final_composite.py                   # Composite score computation script
```

---

## 4. Key Files

| File | Purpose |
|---|---|
| `EVALUATION_STANDARD.md` | Canonical Eval-A+B definition, judge prompt, weighting formula, reproducibility rules |
| `eval_ab/judge_prompts.py` | Fixed `SYSTEM_PROMPT` + `JUDGE_PROMPT_TEMPLATE` — do not change without updating the standard |
| `outputs/stage2_v2_*/eval_ab/_eval_ab_combined.json` | Machine-readable summary of all metrics for both splits |
| `outputs/stage2_v2_*/eval_ab/eval_ab_report.md` | Human-readable evaluation report |
| `stage2_v2_report_completed_dev.docx` | Original report (dev + test, Eval-A+B only) |
| `stage2_v2_report_composite_update_filled.docx` | Updated report with Final Composite section added |
| `compute_final_composite.py` | Computes final composite scores for dev + test; generates 4 visuals |
| `outputs/stage2_v2_*/final_composite/` | Composite output files: scores, summary, by_decision, visuals |

---

## 5. How to Re-run

```bash
# Rebuild Decision KB (one-time, ~5 min)
python3 stage1/phase1/build_kb.py

# Rebuild Response KB (one-time, ~5 min)
python3 stage2/build_response_kb.py

# Run dev set pipeline (Stage 1 + Stage 2 + Eval-A+B)
python3 run_full_eval.py

# Run test set pipeline (unified single pass)
python3 run_test_pipeline.py \
  --test-path dataset_split/dataset_split/test.jsonl \
  --output-dir outputs/stage2_v2_test_set

# Re-run LLM judge on existing judge_sheet.csv
python3 eval_ab/run_llm_judge_full.py \
  --judge-sheet outputs/stage2_v2_test_set/eval_ab/judge_sheet.csv \
  --output-dir  outputs/stage2_v2_test_set/eval_ab \
  --workers 5

# Regenerate architecture diagrams (Figures 1/2/3)
python3 generate_arch_diagrams.py

# Recompute final composite scores (both dev and test)
python3 compute_final_composite.py
```

---

## 6. Known Limitations

| Issue | Detail |
|---|---|
| ESCALATE F1 = 0.748 (test) | Weakest class; some ESCALATE cases misrouted to ASK_BACK |
| REFUSE class | Only 12 true samples in test set — F1=1.0 is not statistically meaningful |
| Eval-B judge | deepseek-v4-flash used for both dev and test; same judge = fair comparison but not model-agnostic |
| Unsafe answer rate | Test (8.45%) is better than dev (10.25%); still above 0% — some high-risk cases misclassified as ANSWER |
| dataset_split nesting | `dataset_split/dataset_split/` double nesting is hardcoded in all Stage 1 scripts — do not flatten |

---

## 7. Constraints — Do Not Change Without Review

- `eval_ab/judge_prompts.py` — any change invalidates comparability with existing judge_results.csv
- `llm_config.py` temperature — must stay T=0 per EVALUATION_STANDARD.md §6.6
- `stage1/` path — `run_full_eval.py` and `run_test_pipeline.py` add `stage1/` to `sys.path`; if stage1 is moved, update both entry scripts
- `stage1/chroma_db/` and `response_chroma_db/` — pre-built; only rebuild if training data changes
