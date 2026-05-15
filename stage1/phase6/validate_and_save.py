import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phase3.definitions import is_valid_label, normalize_label

RAW_INPUT  = "../outputs/dev_set/phase5_raw.json"
OUT_DIR    = "../outputs/dev_set"

RESULTS_CSV    = "results.csv"
FULL_JSONL     = "decision_layer_outputs.jsonl"

EVAL_A_FIELDS  = ["sample_id", "instruction", "category", "intent",
                   "true_decision", "pred_decision"]
FULL_FIELDS    = ["sample_id", "instruction", "category", "intent",
                  "true_decision", "pred_decision", "confidence",
                  "matched_case_ids", "retrieved_case_labels",
                  "decision_reason", "json_parse_success", "invalid_label"]


def validate_record(rec: dict) -> dict:
    """Re-validate and repair a raw record. Returns the finalised record."""
    out = dict(rec)

    # Re-normalise pred_decision in case it arrived as a synonym
    raw_pred = rec.get("pred_decision") or ""
    if raw_pred:
        normed = normalize_label(raw_pred)
        out["pred_decision"] = normed if is_valid_label(normed) else None

    # Mark invalid if pred_decision still not canonical
    if not out.get("pred_decision"):
        out["invalid_label"]      = True
        out["json_parse_success"] = False

    # Ensure boolean fields
    out["json_parse_success"] = bool(out.get("json_parse_success", False))
    out["invalid_label"]      = bool(out.get("invalid_label", False))

    # Confidence must be float
    try:
        out["confidence"] = float(out.get("confidence") or 0.0)
    except (TypeError, ValueError):
        out["confidence"] = 0.0

    return out


def save_results_csv(records: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FULL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = dict(rec)
            row["matched_case_ids"]    = json.dumps(rec.get("matched_case_ids", []))
            row["retrieved_case_labels"] = json.dumps(rec.get("retrieved_case_labels", []))
            writer.writerow(row)


def save_full_jsonl(records: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def print_validation_report(records: list[dict]) -> None:
    total      = len(records)
    parsed_ok  = sum(1 for r in records if r["json_parse_success"])
    invalid    = sum(1 for r in records if r["invalid_label"])
    fallback   = sum(1 for r in records if not r["pred_decision"])

    from collections import Counter
    label_dist = Counter(r["true_decision"] for r in records)
    pred_dist  = Counter(r["pred_decision"] for r in records if r["pred_decision"])

    errors = [r for r in records if r["true_decision"] != r.get("pred_decision")]

    print("=" * 65)
    print("PHASE 6 — VALIDATION REPORT")
    print("=" * 65)
    print(f"\n  Total records       : {total}")
    print(f"  JSON parse success  : {parsed_ok} / {total}")
    print(f"  Invalid labels      : {invalid}")
    print(f"  Unparseable (None)  : {fallback}")

    print(f"\n  True label distribution:")
    for label in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
        print(f"    {label:<10} {label_dist.get(label, 0):>4}")

    print(f"\n  Pred label distribution:")
    for label in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
        print(f"    {label:<10} {pred_dist.get(label, 0):>4}")

    print(f"\n  Misclassified ({len(errors)}):")
    if errors:
        for r in errors:
            print(f"    {r['sample_id']}  "
                  f"true={r['true_decision']:<10} "
                  f"pred={r.get('pred_decision') or 'NONE':<10}  "
                  f"{r['instruction'][:60]}")
    else:
        print("    none")


def main():
    base      = os.path.dirname(os.path.abspath(__file__))
    raw_path  = os.path.join(base, RAW_INPUT)
    out_dir   = os.path.join(base, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading raw results from {raw_path} ...")
    with open(raw_path, encoding="utf-8") as f:
        raw_records = json.load(f)
    print(f"  {len(raw_records)} records loaded")

    validated = [validate_record(r) for r in raw_records]

    print_validation_report(validated)

    csv_path   = os.path.join(out_dir, RESULTS_CSV)
    jsonl_path = os.path.join(out_dir, FULL_JSONL)

    save_results_csv(validated, csv_path)
    save_full_jsonl(validated, jsonl_path)

    print(f"\n  Saved → {csv_path}")
    print(f"  Saved → {jsonl_path}")
    print("\n" + "=" * 65)
    print("Phase 6 complete. results.csv ready for Eval-A (Phase 7).")
    print("=" * 65)


if __name__ == "__main__":
    main()
