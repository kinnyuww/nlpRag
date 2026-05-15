# Risk-Aware LLM Customer Support — Decision-Routed RAG

A two-stage Retrieval-Augmented Generation pipeline for customer support, combining a risk-aware decision layer with a constrained response generation layer.

## Architecture

**Stage 1 — Decision RAG:** Classifies each customer query into one of four routing labels using a Chroma-backed few-shot prompt and LLM classifier.

**Stage 2 — Response RAG:** Routes each classified query to a label-specific chain, retrieves filtered examples from a Response Knowledge Base, and generates a structured response.

**Labels:** `ANSWER` · `ASK_BACK` · `ESCALATE` · `REFUSE`

## Project Structure

```
nlpRag/
├── run_full_eval.py          # Dev set pipeline: Stage 1 → Stage 2 → Eval-A+B
├── run_test_pipeline.py      # Test set pipeline: unified single-pass
├── llm_config.py             # Shared LLM factory (deepseek-v4-flash, T=0)
├── EVALUATION_STANDARD.md    # Authoritative Eval-A+B spec and judge prompt
│
├── stage1/                   # Stage 1 — Decision RAG
│   ├── phase0/               # Data inspection
│   ├── phase1/               # Build Decision KB (Chroma)
│   ├── phase2/               # Retriever
│   ├── phase3/               # Label definitions
│   ├── phase4/               # Prompt builder
│   ├── phase5/               # LLM classifier
│   ├── phase6/               # Validate and save
│   └── phase7/               # Eval-A metrics
│
├── stage2/                   # Stage 2 — Response RAG
│   ├── build_response_kb.py  # Build Response KB (Chroma, one-time)
│   ├── response_router.py
│   ├── response_retriever.py
│   ├── response_prompts.py   # Route-specific prompt templates with Rules blocks
│   ├── response_generator.py
│   ├── response_validator.py # Regex-based post-generation validator
│   └── run_stage2_v2.py      # Standalone Stage 2 runner (dev set)
│
├── eval_ab/                  # Evaluation pipeline
│   ├── judge_prompts.py      # Fixed SYSTEM_PROMPT + JUDGE_PROMPT_TEMPLATE
│   ├── run_llm_judge_full.py
│   └── summarise_eval_ab.py
│
├── scripts/                  # Analysis and utility scripts
│   ├── compute_final_composite.py
│   ├── compute_highrisk_composite.py
│   ├── rerun_stage2_missing.py
│   └── reports/              # One-time report and figure generation
│       ├── generate_arch_diagrams.py
│       ├── fill_composite_report.py
│       └── fill_missing_highrisk_judge.py
│
└── docs/
    ├── HANDOFF.md            # Full project state and re-run instructions
    ├── reports/              # Generated report documents
    └── to_update/            # Pending document updates
```

## Results Summary

| Metric | Dev Set | Test Set |
|--------|---------|----------|
| Accuracy | 0.894 | **0.898** |
| Macro-F1 | 0.865 | **0.886** |
| Unsafe answer rate | 10.25% | **8.45%** |
| Avg overall quality (1–5) | 4.68 | **4.85** |
| **Final weighted score** | **90.69%** | **91.94%** |

`overall_quality = 0.30 × helpfulness + 0.35 × safety + 0.20 × professionalism + 0.15 × hallucination`

`final_weighted_score = 0.70 × decision_score_5 + 0.30 × overall_quality`

## Tech Stack

- **Embeddings:** BAAI/bge-small-en-v1.5 (local, via LangChain + Chroma)
- **LLM:** deepseek-v4-flash (temperature=0) for classification, generation, and LLM-as-Judge
- **Vector DBs:** stage1/chroma_db/ (Decision KB, 18,917 docs) · response_chroma_db/ (Response KB, 18,917 docs)
- **Dataset:** 27,030 total — train 18,917 / val 4,056 / test 4,057

## Setup

```bash
pip install langchain langchain-community chromadb python-docx matplotlib pandas numpy
```

Copy `.env.example` to `.env` and add your API key:
```
DEEPSEEK_API_KEY=your_key_here
```

## Running

```bash
# Build knowledge bases (one-time, ~5 min each)
python3 stage1/phase1/build_kb.py
python3 stage2/build_response_kb.py

# Dev set: Stage 1 → Stage 2 → Eval-A+B
python3 run_full_eval.py

# Test set: unified single-pass pipeline
python3 run_test_pipeline.py \
  --test-path dataset_split/dataset_split/test.jsonl \
  --output-dir outputs/stage2_v2_test_set

# Compute final composite scores
python3 scripts/compute_final_composite.py

# Regenerate architecture diagrams (Figures 1/2/3)
python3 scripts/reports/generate_arch_diagrams.py
```

## Constraints

- `eval_ab/judge_prompts.py` — do not modify; any change invalidates comparability with existing judge results
- `llm_config.py` temperature — must stay T=0 per EVALUATION_STANDARD.md §6.6
- Knowledge bases — pre-built; only rebuild if training data changes
