"""
Join stage2 output with val.jsonl to get true_decision + reference_response.
Produces: judge_sheet.csv
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_PATH   = os.path.join(BASE, "dataset_split/dataset_split/val.jsonl")

LABEL_MAP = {
    "answer":   "ANSWER",
    "ask back": "ASK_BACK",
    "escalate": "ESCALATE",
    "refuse":   "REFUSE",
}

JUDGE_SHEET_FIELDS = [
    "sample_id", "instruction", "category", "intent",
    "true_decision", "pred_decision",
    "reference_response", "reference_response_available",
    "pred_response", "decision_reason",
    "response_strategy", "response_validation_passed",
    "response_route", "response_json_parse_success",
]


def _normalize_label(raw: str) -> str:
    return LABEL_MAP.get(raw.strip().lower(), raw.strip().upper())


def _load_val_index(val_path: str, sample_prefix: str = "val") -> dict:
    index = {}
    with open(val_path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec       = json.loads(line)
            sample_id = f"{sample_prefix}_{i:06d}"
            index[sample_id] = {
                "true_decision":         _normalize_label(rec["label"]),
                "reference_response":    rec.get("response", "").strip(),
            }
    return index


def build_eval_ab_sheet(
    stage2_jsonl: str,
    output_dir:   str,
    val_path:     str = VAL_PATH,
    sample_prefix: str = "val",
) -> str:
    val_index = _load_val_index(val_path, sample_prefix=sample_prefix)
    print(f"Val index loaded: {len(val_index)} records")

    records = []
    with open(stage2_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    rows = []
    missing_val = 0
    for r in records:
        sid    = r["sample_id"]
        val    = val_index.get(sid, {})
        if not val:
            missing_val += 1

        ref_response = val.get("reference_response", "")
        row = {
            "sample_id":                    sid,
            "instruction":                  r["instruction"],
            "category":                     r["category"],
            "intent":                       r["intent"],
            "true_decision":                val.get("true_decision", ""),
            "pred_decision":                r["pred_decision"],
            "reference_response":           ref_response,
            "reference_response_available": bool(ref_response),
            "pred_response":                r.get("pred_response", "") or "",
            "decision_reason":              r.get("decision_reason", ""),
            "response_strategy":            r.get("response_strategy", ""),
            "response_validation_passed":   r.get("response_validation_passed", False),
            "response_route":               r.get("response_route", ""),
            "response_json_parse_success":  r.get("response_json_parse_success", False),
        }
        rows.append(row)

    if missing_val:
        print(f"  Warning: {missing_val} records not found in val.jsonl")

    out_path = os.path.join(output_dir, "judge_sheet.csv")
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JUDGE_SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # also save readable MD (first 5 rows per decision)
    _save_judge_sheet_md(rows, os.path.join(output_dir, "judge_sheet.md"))

    print(f"Judge sheet ({len(rows)} rows) → {out_path}")
    return out_path


def _save_judge_sheet_md(rows: list[dict], path: str) -> None:
    from collections import defaultdict
    by_dec = defaultdict(list)
    for r in rows:
        by_dec[r["pred_decision"]].append(r)

    with open(path, "w", encoding="utf-8") as f:
        f.write("# Eval-A+B Judge Sheet (preview)\n\n")
        for dec in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
            f.write(f"## {dec}\n\n")
            sample = by_dec[dec][:3]
            for r in sample:
                f.write(f"**{r['sample_id']}** | true={r['true_decision']} pred={r['pred_decision']}\n\n")
                f.write(f"*Instruction:* {r['instruction']}\n\n")
                f.write(f"*Reference:* {r['reference_response'][:150]}...\n\n" if r['reference_response'] else "*Reference:* N/A\n\n")
                f.write(f"*Generated:* {(r['pred_response'] or '(none)')[:200]}...\n\n")
                f.write("---\n\n")


def main() -> None:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-output", default=os.path.join(BASE, "outputs/stage2_v2_dev_set/stage2_response_output.jsonl"))
    p.add_argument("--output-dir",    default=os.path.join(BASE, "outputs/stage2_v2_dev_set/eval_ab"))
    p.add_argument("--val-path",      default=VAL_PATH,
                   help="Ground-truth JSONL (val.jsonl or test.jsonl)")
    p.add_argument("--sample-prefix", default="val",
                   help="sample_id prefix used in stage2 output (val or test)")
    args = p.parse_args()
    build_eval_ab_sheet(args.stage2_output, args.output_dir,
                        val_path=args.val_path, sample_prefix=args.sample_prefix)


if __name__ == "__main__":
    main()
