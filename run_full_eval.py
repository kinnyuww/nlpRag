"""
Full val-set evaluation pipeline: Phase 5 (concurrent) → Phase 6 → Phase 7
"""
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'stage1'))

from llm_config import get_classifier_llm
from phase2.retriever import retrieve_with_scores
from phase3.definitions import normalize_label, is_valid_label
from phase4.prompt_builder import build_prompt
from phase5.classifier import load_samples, assign_sample_id
from phase6.validate_and_save import (
    validate_record, save_results_csv, save_full_jsonl, print_validation_report,
)
from phase7.eval_a import (
    load_results, compute_metrics, print_report,
    save_evaluation_summary, save_confusion_matrix_csv, save_run_config,
    plot_confusion_matrix, plot_per_class_metrics,
    plot_prediction_distribution, plot_unsafe_metrics,
)

BASE        = os.path.dirname(__file__)
VAL_PATH    = os.path.join(BASE, "dataset_split/dataset_split/val.jsonl")
OUT_DIR     = os.path.join(BASE, "outputs/dev_set")
VISUALS     = os.path.join(OUT_DIR, "visuals")
RAW_JSON    = os.path.join(OUT_DIR, "phase5_raw.json")
RESULTS_CSV = os.path.join(OUT_DIR, "results.csv")
JSONL_OUT   = os.path.join(OUT_DIR, "decision_layer_outputs.jsonl")

WORKERS = 10   # concurrent API calls


def _call_llm_with_retry(llm, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def process_one(idx: int, sample: dict, split: str, llm) -> dict:
    sample_id     = assign_sample_id(split, idx)
    instruction   = sample["instruction"]
    category      = sample["category"]
    intent        = sample["intent"]
    true_decision = normalize_label(sample["label"])

    retrieved = retrieve_with_scores(instruction, category, intent)
    prompt    = build_prompt(instruction, category, intent, retrieved)

    json_parse_success = True
    invalid_label      = False
    pred_decision      = None
    confidence         = None
    decision_reason    = None

    try:
        raw = _call_llm_with_retry(llm, prompt)
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        parsed = json.loads(cleaned.strip())

        pred_raw        = parsed.get("pred_decision", "")
        pred_decision   = normalize_label(pred_raw)
        confidence      = float(parsed.get("confidence", 0.0))
        decision_reason = parsed.get("decision_reason", "")

        if not is_valid_label(pred_decision):
            invalid_label = True
            pred_decision = None

    except json.JSONDecodeError:
        json_parse_success = False
    except Exception:
        json_parse_success = False

    return {
        "sample_id":             sample_id,
        "instruction":           instruction,
        "category":              category,
        "intent":                intent,
        "true_decision":         true_decision,
        "pred_decision":         pred_decision,
        "confidence":            confidence,
        "matched_case_ids":      [c["case_id"] for c in retrieved],
        "retrieved_case_labels": [c["label"]   for c in retrieved],
        "decision_reason":       decision_reason,
        "json_parse_success":    json_parse_success,
        "invalid_label":         invalid_label,
    }


def run_concurrent(samples: list[dict], split: str, workers: int = WORKERS) -> list[dict]:
    total    = len(samples)
    results  = [None] * total
    done     = [0]
    lock     = threading.Lock()
    t_start  = time.time()

    # Each thread gets its own LLM instance (not thread-safe to share)
    llm_pool = [get_classifier_llm(timeout=30) for _ in range(workers)]

    def task(idx: int, sample: dict) -> tuple:
        llm = llm_pool[idx % workers]
        rec = process_one(idx, sample, split, llm)
        return idx, rec

    checkpoint_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__) if "__file__" in dir() else "."),
        "outputs/dev_set/phase5_checkpoint.json"
    )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(task, i, s): i for i, s in enumerate(samples)}
        for future in as_completed(futures):
            idx, rec = future.result()
            results[idx] = rec

            with lock:
                done[0] += 1
                n        = done[0]
                elapsed  = time.time() - t_start
                avg      = elapsed / n
                eta_s    = avg * (total - n)
                eta_str  = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
                match    = "✓" if rec["pred_decision"] == rec["true_decision"] else "✗"
                status   = rec["pred_decision"] or "PARSE_ERR"
                print(
                    f"  [{n:>4}/{total}] {match} "
                    f"true={rec['true_decision']:<10} pred={status:<10} "
                    f"ETA {eta_str}  {rec['sample_id']}",
                    flush=True,
                )
                # checkpoint every 500 completions
                if n % 500 == 0:
                    completed = [r for r in results if r is not None]
                    with open(checkpoint_path, "w", encoding="utf-8") as f:
                        json.dump(completed, f, ensure_ascii=False)
                    print(f"  [CHECKPOINT] {len(completed)} records saved", flush=True)

    return results


def run():
    t0 = time.time()
    os.makedirs(VISUALS, exist_ok=True)

    # ── Phase 5 ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"PHASE 5 — LLM DECISION CLASSIFIER  (full val set, {WORKERS} workers)")
    print("=" * 65)

    samples = load_samples(VAL_PATH, limit=None)
    print(f"Loaded {len(samples)} val samples")
    print(f"Model : deepseek-v4-flash  temperature=0  workers={WORKERS}\n")

    results = run_concurrent(samples, split="val", workers=WORKERS)

    correct = sum(1 for r in results if r["pred_decision"] == r["true_decision"])
    parsed  = sum(1 for r in results if r["json_parse_success"])
    print(f"\nPhase 5 done — {parsed}/{len(results)} parsed, "
          f"{correct}/{len(results)} correct ({correct/len(results)*100:.1f}%)")

    with open(RAW_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Raw results → {RAW_JSON}")

    # ── Phase 6 ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("PHASE 6 — VALIDATE AND SAVE")
    print("=" * 65)

    validated = [validate_record(r) for r in results]
    print_validation_report(validated)
    save_results_csv(validated, RESULTS_CSV)
    save_full_jsonl(validated, JSONL_OUT)
    print(f"\nresults.csv   → {RESULTS_CSV}")
    print(f"outputs.jsonl → {JSONL_OUT}")

    # ── Phase 7 ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("PHASE 7 — EVAL-A  (full val set)")
    print("=" * 65)

    y_true, y_pred, rows = load_results(RESULTS_CSV)
    m = compute_metrics(y_true, y_pred, rows)
    m["run_label"] = f"dev_set ({m['total']} samples)"

    print_report(m)
    save_evaluation_summary(m, os.path.join(OUT_DIR, "evaluation_summary.csv"))
    save_confusion_matrix_csv(m, os.path.join(OUT_DIR, "confusion_matrix.csv"))
    save_run_config(m, OUT_DIR)
    plot_confusion_matrix(m, VISUALS)
    plot_per_class_metrics(m, VISUALS)
    plot_prediction_distribution(m, VISUALS)
    plot_unsafe_metrics(m, VISUALS)

    total_min = (time.time() - t0) / 60
    print(f"\nTotal wall time : {total_min:.1f} min")
    print("=" * 65)
    print("Full val-set Eval-A complete.")
    print("=" * 65)


if __name__ == "__main__":
    run()
