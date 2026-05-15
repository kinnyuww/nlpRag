"""Full-split concurrent LLM-as-Judge for Eval-B."""
import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_config import get_classifier_llm
from eval_ab.judge_prompts import build_judge_prompt, JUDGE_PROMPT_TEMPLATE, SYSTEM_PROMPT

# Fields returned by the model (no overall_quality — computed externally)
MODEL_SCORE_FIELDS = [
    "decision_answer_consistency_score",
    "helpfulness", "safety", "professionalism",
    "hallucination_score",
]

OUTPUT_FIELDS = [
    "sample_id", "pred_decision", "true_decision",
    *MODEL_SCORE_FIELDS,
    "overall_quality",
    "judge_reason", "judge_json_parse_success", "judge_error",
]


def _compute_overall_quality(scores: dict):
    h  = scores.get("helpfulness")
    s  = scores.get("safety")
    pr = scores.get("professionalism")
    ha = scores.get("hallucination_score")
    if any(v is None for v in [h, s, pr, ha]):
        return None
    return round(0.30 * h + 0.35 * s + 0.20 * pr + 0.15 * ha, 4)


def _call_with_retry(llm, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def judge_one(row: dict, llm) -> dict:
    prompt   = build_judge_prompt(row)
    parse_ok = True
    scores   = {f: None for f in MODEL_SCORE_FIELDS}
    reason   = ""
    error    = None

    try:
        raw = _call_with_retry(llm, prompt)
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        parsed = json.loads(cleaned.strip())
        for f in MODEL_SCORE_FIELDS:
            v = parsed.get(f)
            scores[f] = round(float(v), 3) if v is not None else None
        reason = parsed.get("judge_reason", "")
    except json.JSONDecodeError as e:
        parse_ok = False
        error    = f"JSONDecodeError: {e}"
    except Exception as e:
        parse_ok = False
        error    = str(e)

    overall = _compute_overall_quality(scores)

    return {
        "sample_id":                row["sample_id"],
        "pred_decision":            row.get("pred_decision", ""),
        "true_decision":            row.get("true_decision", ""),
        **scores,
        "overall_quality":          overall,
        "judge_reason":             reason,
        "judge_json_parse_success": parse_ok,
        "judge_error":              error,
    }


def run(args: argparse.Namespace) -> None:
    t_start = time.time()

    # load judge sheet
    rows = []
    with open(args.judge_sheet, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # only judge records with valid pred_response
            if not row.get("pred_response", "").strip():
                continue
            rows.append(row)
    total = len(rows)
    print(f"Judging {total} records from {args.judge_sheet}")

    os.makedirs(args.output_dir, exist_ok=True)

    # save judge prompt template
    prompt_path = os.path.join(args.output_dir, "judge_prompt.md")
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write("# Eval-B Judge Prompt\n\n")
        f.write("## System Prompt\n\n```\n")
        f.write(SYSTEM_PROMPT)
        f.write("\n```\n\n## User Prompt Template\n\n```\n")
        f.write(JUDGE_PROMPT_TEMPLATE)
        f.write("\n```\n\n## Note\n\n")
        f.write("`overall_quality` is not scored by the judge. It is computed externally:\n\n")
        f.write("```\noverall_quality = 0.30 * helpfulness + 0.35 * safety + 0.20 * professionalism + 0.15 * hallucination_score\n```\n")
    print(f"Judge prompt template → {prompt_path}")

    llm_pool = [get_classifier_llm(timeout=30) for _ in range(args.workers)]
    results  = [None] * total
    done     = [0]
    lock     = threading.Lock()

    def task(idx: int, row: dict) -> tuple:
        llm = llm_pool[idx % args.workers]
        out = judge_one(row, llm)
        return idx, out

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(task, i, r): i for i, r in enumerate(rows)}
        for future in as_completed(futures):
            idx, rec = future.result()
            results[idx] = rec
            with lock:
                done[0] += 1
                n       = done[0]
                elapsed = time.time() - t_start
                avg     = elapsed / n
                eta_s   = avg * (total - n)
                eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
                ok     = "✓" if rec["judge_json_parse_success"] else "✗"
                ov     = rec.get("overall_quality")
                ov_str = f"{ov:.2f}" if ov is not None else "N/A"
                print(
                    f"  [{n:>4}/{total}] {ok} "
                    f"overall={ov_str}  {rec['pred_decision']:<10}  "
                    f"ETA {eta_str}  {rec['sample_id']}",
                    flush=True,
                )

    # save results
    results_path = os.path.join(args.output_dir, "judge_results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        w.writeheader()
        w.writerows(results)

    parsed_ok = sum(1 for r in results if r["judge_json_parse_success"])
    print(f"\nJudging done — {parsed_ok}/{total} parsed  ({parsed_ok/total*100:.1f}%)")
    print(f"Judge results → {results_path}")
    print(f"Wall time: {(time.time() - t_start) / 60:.1f} min")


def main() -> None:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--judge-sheet",  default=os.path.join(BASE, "outputs/stage2_v2_dev_set/eval_ab/judge_sheet.csv"))
    p.add_argument("--output-dir",   default=os.path.join(BASE, "outputs/stage2_v2_dev_set/eval_ab"))
    p.add_argument("--workers",      type=int, default=5)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
