import json
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm_config import get_classifier_llm
from phase2.retriever import retrieve_with_scores
from phase3.definitions import normalize_label, is_valid_label
from phase4.prompt_builder import build_prompt

DATA_DIR = "../dataset_split/dataset_split"


def load_samples(path: str, limit: Optional[int] = None) -> list[dict]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def assign_sample_id(split: str, idx: int) -> str:
    return f"{split}_{idx + 1:06d}"


def _call_llm_with_retry(llm, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e


def run_classifier(
    samples: list[dict],
    split: str,
    llm,
    delay: float = 0.1,
) -> list[dict]:
    results = []
    total   = len(samples)
    t_start = time.time()

    for i, sample in enumerate(samples):
        sample_id     = assign_sample_id(split, i)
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
        matched_case_ids   = [c["case_id"] for c in retrieved]
        retrieved_labels   = [c["label"] for c in retrieved]

        try:
            raw_output = _call_llm_with_retry(llm, prompt)

            cleaned = raw_output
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
        except Exception as e:
            json_parse_success = False

        record = {
            "sample_id":             sample_id,
            "instruction":           instruction,
            "category":              category,
            "intent":                intent,
            "true_decision":         true_decision,
            "pred_decision":         pred_decision,
            "confidence":            confidence,
            "matched_case_ids":      matched_case_ids,
            "retrieved_case_labels": retrieved_labels,
            "decision_reason":       decision_reason,
            "json_parse_success":    json_parse_success,
            "invalid_label":         invalid_label,
        }
        results.append(record)

        elapsed = time.time() - t_start
        avg     = elapsed / (i + 1)
        eta_s   = avg * (total - i - 1)
        eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"

        status = pred_decision if pred_decision else "PARSE_ERR"
        match  = "✓" if pred_decision == true_decision else "✗"
        print(
            f"  [{i + 1:>4}/{total}] {match} "
            f"true={true_decision:<10} pred={status:<10} "
            f"ETA {eta_str}  {sample_id}",
            flush=True,
        )

        if delay > 0:
            time.sleep(delay)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50,
                        help="Number of val samples to run (default 50; 0 = full)")
    parser.add_argument("--delay", type=float, default=0.1,
                        help="Seconds between API calls (default 0.1)")
    args = parser.parse_args()

    base      = os.path.dirname(os.path.abspath(__file__))
    val_path  = os.path.join(base, DATA_DIR, "val.jsonl")
    limit     = args.limit if args.limit > 0 else None

    label = f"{limit} samples" if limit else "full val set"
    print("=" * 65)
    print(f"PHASE 5 — LLM DECISION CLASSIFIER  ({label})")
    print("=" * 65)

    samples = load_samples(val_path, limit=limit)
    print(f"Loaded {len(samples)} val samples")
    print(f"Model : deepseek-v4-flash  temperature=0\n")

    llm     = get_classifier_llm()
    results = run_classifier(samples, split="val", llm=llm, delay=args.delay)

    correct = sum(1 for r in results
                  if r["pred_decision"] == r["true_decision"])
    parsed  = sum(1 for r in results if r["json_parse_success"])
    invalid = sum(1 for r in results if r["invalid_label"])

    print(f"\n{'─' * 65}")
    print(f"Total        : {len(results)}")
    print(f"JSON parsed  : {parsed} / {len(results)}")
    print(f"Invalid label: {invalid}")
    print(f"Correct      : {correct} / {len(results)}  "
          f"({correct / len(results) * 100:.1f}% raw accuracy)")
    print("─" * 65)
    print("Results will be saved and evaluated in Phase 6.")

    out_path = os.path.join(base, "../outputs/dev_set/phase5_raw.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Raw results saved → {out_path}")
