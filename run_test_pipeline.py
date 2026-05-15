"""
Unified test-set pipeline: Stage 1 → Stage 2 in one pass per record.
No intermediate routing file. All original Stage 1 and Stage 2 logic preserved.

Stage 1 logic: identical to run_full_eval.py :: process_one()
Stage 2 logic: identical to stage2/response_generator.py :: generate_response()
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stage1'))

# Stage 1 imports — same as run_full_eval.py
from llm_config import get_classifier_llm
from phase2.retriever import retrieve_with_scores
from phase3.definitions import normalize_label, is_valid_label
from phase4.prompt_builder import build_prompt
from phase5.classifier import load_samples, assign_sample_id
from phase6.validate_and_save import validate_record as s1_validate_record

# Stage 2 imports — same as stage2/response_generator.py
from stage2.build_response_kb import build_response_kb, DEFAULT_CHROMA_DIR, DEFAULT_TRAIN_PATH
from stage2.response_router import route_response_chain
from stage2.response_retriever import retrieve_response_context
from stage2.response_prompts import build_response_prompt
from stage2.response_validator import validate_record as s2_validate_record

BASE      = os.path.dirname(os.path.abspath(__file__))
TEST_PATH = os.path.join(BASE, "dataset_split/dataset_split/test.jsonl")
OUT_DIR   = os.path.join(BASE, "outputs/stage2_v2_test_set")

STAGE2_PROMPT_VERSION = "stage2_v2_response_rag"

OUTPUT_FIELDS = [
    # identifiers
    "sample_id", "instruction", "category", "intent",
    # Stage 1 outputs
    "pred_decision", "confidence", "decision_reason",
    "matched_case_ids", "retrieved_case_labels",
    "s1_json_parse_success", "s1_invalid_label",
    # Stage 2 outputs
    "response_route",
    "retrieved_response_doc_ids", "retrieved_response_context_preview",
    "pred_response", "response_strategy", "internal_handoff_summary",
    "response_json_parse_success", "response_validation_passed",
    "response_validation_flags", "response_error",
    "stage2_model", "stage2_prompt_version", "stage2_retrieval_top_k",
]


# ── shared retry helper ───────────────────────────────────────────

def _call_with_retry(llm, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


# ── unified per-record task ───────────────────────────────────────

def process_one_full(idx: int, sample: dict, llm, top_k: int = 4) -> dict:
    """
    Stage 1 (classify) → Stage 2 (generate) for one record.
    Logic is identical to run_full_eval.py::process_one +
    stage2/response_generator.py::generate_response, chained directly.
    """
    sample_id     = assign_sample_id("test", idx)
    instruction   = sample["instruction"]
    category      = sample["category"]
    intent        = sample["intent"]

    # ── STAGE 1: Decision Classification ─────────────────────────
    # (identical to run_full_eval.py::process_one)
    s1_parse_ok   = True
    s1_invalid    = False
    pred_decision: Optional[str] = None
    confidence:    Optional[float] = None
    decision_reason: Optional[str] = None

    retrieved_s1 = retrieve_with_scores(instruction, category, intent)
    prompt_s1    = build_prompt(instruction, category, intent, retrieved_s1)

    try:
        raw = _call_with_retry(llm, prompt_s1)
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        parsed        = json.loads(cleaned.strip())
        pred_raw      = parsed.get("pred_decision", "")
        pred_decision = normalize_label(pred_raw)
        confidence    = float(parsed.get("confidence", 0.0))
        decision_reason = parsed.get("decision_reason", "")
        if not is_valid_label(pred_decision):
            s1_invalid    = True
            pred_decision = None
    except json.JSONDecodeError:
        s1_parse_ok = False
    except Exception:
        s1_parse_ok = False

    # ── STAGE 2: Response Generation ─────────────────────────────
    # (identical to stage2/response_generator.py::generate_response)
    s2_parse_ok   = False
    pred_response: Optional[str] = None
    response_strategy: Optional[str] = None
    internal_handoff: Optional[str] = None
    s2_error: Optional[str] = None
    retrieved_s2 = []

    if s1_parse_ok and pred_decision:
        response_route = route_response_chain(pred_decision)
        retrieved_s2   = retrieve_response_context(
            instruction, category, intent, pred_decision, top_k=top_k
        )
        prompt_s2 = build_response_prompt(
            instruction, category, intent,
            pred_decision, confidence or 0.0, decision_reason or "",
            retrieved_s2,
        )
        try:
            raw2 = _call_with_retry(llm, prompt_s2)
            cleaned2 = raw2
            if cleaned2.startswith("```"):
                cleaned2 = cleaned2.split("```")[1]
                if cleaned2.startswith("json"):
                    cleaned2 = cleaned2[4:]
            parsed2           = json.loads(cleaned2.strip())
            pred_response     = parsed2.get("pred_response", "").strip()
            response_strategy = parsed2.get("response_strategy", "")
            internal_handoff  = parsed2.get("internal_handoff_summary", None)
            s2_parse_ok       = True
        except json.JSONDecodeError as e:
            s2_error = f"JSONDecodeError: {e}"
        except Exception as e:
            s2_error = str(e)
    else:
        response_route = "ROUTE_ERROR"
        s2_error = "Stage 1 parse failed — no pred_decision available"

    record = {
        "sample_id":                       sample_id,
        "instruction":                     instruction,
        "category":                        category,
        "intent":                          intent,
        # Stage 1
        "pred_decision":                   pred_decision,
        "confidence":                      confidence,
        "decision_reason":                 decision_reason,
        "matched_case_ids":                [c["case_id"] for c in retrieved_s1],
        "retrieved_case_labels":           [c["label"]   for c in retrieved_s1],
        "s1_json_parse_success":           s1_parse_ok,
        "s1_invalid_label":                s1_invalid,
        # Stage 2
        "response_route":                  response_route,
        "retrieved_response_doc_ids":      [r["case_id"] for r in retrieved_s2],
        "retrieved_response_context_preview": (
            retrieved_s2[0]["response"][:200] if retrieved_s2 else ""
        ),
        "pred_response":                   pred_response,
        "response_strategy":               response_strategy,
        "internal_handoff_summary":        internal_handoff,
        "response_json_parse_success":     s2_parse_ok,
        "response_validation_passed":      False,
        "response_validation_flags":       [],
        "response_error":                  s2_error,
        "stage2_model":                    "deepseek-v4-flash",
        "stage2_prompt_version":           STAGE2_PROMPT_VERSION,
        "stage2_retrieval_top_k":          top_k,
    }

    # Stage 2 validation (same as stage2/response_validator.py)
    if s2_parse_ok and pred_response:
        s2_validate_record(record)

    return record


# ── checkpoint helpers ────────────────────────────────────────────

def _latest_checkpoint(ckpt_dir: str) -> tuple:
    if not os.path.isdir(ckpt_dir):
        return None, []
    files = sorted(
        [f for f in os.listdir(ckpt_dir) if f.startswith("test_checkpoint_") and f.endswith(".jsonl")],
        key=lambda x: int(x.replace("test_checkpoint_", "").replace(".jsonl", "")),
    )
    if not files:
        return None, []
    path = os.path.join(ckpt_dir, files[-1])
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return path, records


def _save_checkpoint(records: list, ckpt_dir: str, n: int) -> None:
    path = os.path.join(ckpt_dir, f"test_checkpoint_{n}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── output helpers ────────────────────────────────────────────────

def _save_jsonl(records: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _save_csv(records: list, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            row = dict(r)
            for lf in ["matched_case_ids", "retrieved_case_labels",
                       "retrieved_response_doc_ids", "response_validation_flags"]:
                if isinstance(row.get(lf), list):
                    row[lf] = json.dumps(row[lf])
            w.writerow(row)


def _update_progress(path: str, done: int, total: int, t_start: float,
                     s1_ok: int, s2_ok: int, passed: int,
                     dec_counter: Counter, resumed: int) -> None:
    elapsed = time.time() - t_start
    avg     = elapsed / done if done else 0
    eta_s   = avg * (total - done)
    with open(path, "w") as f:
        json.dump({
            "status":            "running",
            "total":             total + resumed,
            "completed":         done + resumed,
            "remaining":         total - done,
            "new_this_run":      done,
            "s1_parse_ok":       s1_ok,
            "s2_parse_ok":       s2_ok,
            "validation_passed": passed,
            "decision_counts":   dict(dec_counter),
            "elapsed_min":       round(elapsed / 60, 1),
            "eta_min":           round(eta_s / 60, 1),
            "avg_sec_per_rec":   round(avg, 2),
            "last_updated":      time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, f, indent=2)


# ── main runner ───────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    t_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir      = os.path.join(args.output_dir, "checkpoints")
    progress_path = os.path.join(args.output_dir, "test_progress.json")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── verify Response KB exists ─────────────────────────────────
    print("\n" + "=" * 65)
    print("TEST PIPELINE — VERIFY KNOWLEDGE BASES")
    print("=" * 65)
    _, _ = build_response_kb(
        train_path=DEFAULT_TRAIN_PATH,
        chroma_dir=DEFAULT_CHROMA_DIR,
        force_rebuild=False,   # never rebuild on test run
    )

    # ── load test samples ─────────────────────────────────────────
    print("\n" + "=" * 65)
    print("TEST PIPELINE — LOAD TEST SET")
    print("=" * 65)
    all_samples = load_samples(args.input, limit=None)
    if args.limit:
        all_samples = all_samples[:args.limit]
        print(f"  (limited to {args.limit} records)")
    print(f"  Loaded {len(all_samples)} test samples from {args.input}")

    # ── checkpoint resume ─────────────────────────────────────────
    ckpt_path, resumed_records = _latest_checkpoint(ckpt_dir)
    resumed_ids = {r["sample_id"] for r in resumed_records}
    if resumed_records and args.resume:
        print(f"\n[RESUME] {ckpt_path}")
        print(f"[RESUME] {len(resumed_records)} records already done — skipping")
        # re-index to preserve order: skip already-done by index
        samples_todo = [s for i, s in enumerate(all_samples)
                        if assign_sample_id("test", i) not in resumed_ids]
        start_offset = len(all_samples) - len(samples_todo)
    else:
        if resumed_records:
            print(f"\n[INFO] Checkpoint found but --resume not set — starting fresh")
        samples_todo   = all_samples
        resumed_records = []
        resumed_ids     = set()
        start_offset    = 0

    total_all = len(all_samples)
    total_new = len(samples_todo)
    resumed_n = len(resumed_records)

    print(f"\n  Total test records : {total_all}")
    print(f"  Already done       : {resumed_n}")
    print(f"  To process         : {total_new}")

    # ── concurrent pipeline ───────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"TEST PIPELINE — STAGE 1 + STAGE 2  ({args.workers} workers)")
    print("=" * 65)

    llm_pool    = [get_classifier_llm(timeout=30) for _ in range(args.workers)]
    new_results = [None] * total_new
    done_count  = [0]
    s1_ok_cnt   = [0]
    s2_ok_cnt   = [0]
    passed_cnt  = [0]
    dec_counter = Counter()
    lock        = threading.Lock()

    # compute the actual sample index for assign_sample_id
    def true_idx(local_idx: int) -> int:
        return start_offset + local_idx

    _update_progress(progress_path, 0, total_new, t_start, 0, 0, 0, dec_counter, resumed_n)

    def task(local_idx: int, sample: dict) -> tuple:
        llm = llm_pool[local_idx % args.workers]
        out = process_one_full(true_idx(local_idx), sample, llm, top_k=args.top_k)
        return local_idx, out

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(task, i, s): i for i, s in enumerate(samples_todo)}
        for future in as_completed(futures):
            local_idx, rec = future.result()
            new_results[local_idx] = rec

            with lock:
                done_count[0] += 1
                n = done_count[0]
                if rec.get("s1_json_parse_success"):
                    s1_ok_cnt[0] += 1
                if rec.get("response_json_parse_success"):
                    s2_ok_cnt[0] += 1
                if rec.get("response_validation_passed"):
                    passed_cnt[0] += 1
                if rec.get("pred_decision"):
                    dec_counter[rec["pred_decision"]] += 1

                elapsed = time.time() - t_start
                avg     = elapsed / n
                eta_s   = avg * (total_new - n)
                eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
                s1_ok = "✓" if rec.get("s1_json_parse_success") else "✗"
                s2_ok = "✓" if rec.get("response_json_parse_success") else "✗"
                print(
                    f"  [{n + resumed_n:>4}/{total_all}] S1{s1_ok} S2{s2_ok} "
                    f"decision={str(rec.get('pred_decision')):<10} "
                    f"ETA {eta_str}  {rec['sample_id']}",
                    flush=True,
                )
                do_progress   = (n % 10 == 0)
                do_checkpoint = (n % args.checkpoint_every == 0)
                snap = (n, s1_ok_cnt[0], s2_ok_cnt[0], passed_cnt[0], Counter(dec_counter))

            if do_progress:
                sn, s1s, s2s, ps, sd = snap
                _update_progress(progress_path, sn, total_new, t_start, s1s, s2s, ps, sd, resumed_n)
            if do_checkpoint:
                completed_so_far = resumed_records + [r for r in new_results if r is not None]
                _save_checkpoint(completed_so_far, ckpt_dir, resumed_n + snap[0])
                print(f"  [CHECKPOINT] {len(completed_so_far)} records saved", flush=True)

    # ── merge + save ──────────────────────────────────────────────
    all_results = resumed_records + new_results

    jsonl_path = os.path.join(args.output_dir, "test_response_output.jsonl")
    csv_path   = os.path.join(args.output_dir, "test_response_output.csv")
    _save_jsonl(all_results, jsonl_path)
    _save_csv(all_results,   csv_path)

    total_s1  = sum(1 for r in all_results if r.get("s1_json_parse_success"))
    total_s2  = sum(1 for r in all_results if r.get("response_json_parse_success"))
    total_val = sum(1 for r in all_results if r.get("response_validation_passed"))
    wall_min  = round((time.time() - t_start) / 60, 2)

    config = {
        "input":                 args.input,
        "output_dir":            args.output_dir,
        "total_records":         len(all_results),
        "resumed_from_checkpoint": resumed_n,
        "workers":               args.workers,
        "top_k":                 args.top_k,
        "model":                 "deepseek-v4-flash",
        "s1_parse_success_rate": round(total_s1 / len(all_results), 4) if all_results else 0,
        "s2_parse_success_rate": round(total_s2 / len(all_results), 4) if all_results else 0,
        "validation_pass_rate":  round(total_val / len(all_results), 4) if all_results else 0,
        "wall_time_min":         wall_min,
    }
    with open(os.path.join(args.output_dir, "test_run_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    with open(progress_path, "w") as f:
        json.dump({**config, "status": "done"}, f, indent=2)

    print(f"\nDone — S1 parse {total_s1}/{len(all_results)}, "
          f"S2 parse {total_s2}/{len(all_results)}, "
          f"validation passed {total_val}/{len(all_results)}")
    print(f"Wall time: {wall_min:.1f} min")
    print(f"Outputs → {args.output_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input",            default=TEST_PATH)
    p.add_argument("--output-dir",       default=OUT_DIR)
    p.add_argument("--limit",            type=int, default=None)
    p.add_argument("--workers",          type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--top-k",            type=int, default=4)
    p.add_argument("--resume",           action="store_true")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
