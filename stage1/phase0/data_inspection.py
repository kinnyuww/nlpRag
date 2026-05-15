import json
import os
from collections import Counter, defaultdict

DATA_DIR = "../dataset_split/dataset_split"
SPLITS = {
    "train": "train.jsonl",
    "val":   "val.jsonl",
    "test":  "test.jsonl",
    "test_high_risk": "test_high_risk_only.jsonl",
}

LABEL_MAP = {
    "answer":    "ANSWER",
    "ask back":  "ASK_BACK",
    "escalate":  "ESCALATE",
    "refuse":    "REFUSE",
}
CANONICAL = set(LABEL_MAP.values())
REQUIRED_FIELDS = ["instruction", "category", "intent", "label"]


def normalize_label(raw: str) -> str:
    return LABEL_MAP.get(raw.strip().lower(), raw.strip().upper())


def inspect_split(name: str, path: str) -> dict:
    records = []
    parse_errors = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1

    total = len(records)
    missing_fields = defaultdict(int)
    invalid_labels = []
    label_counter = Counter()
    risk_counter = Counter()
    category_set = set()
    intent_set = set()
    stress_test_count = 0

    for idx, rec in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in rec or rec[field] is None or str(rec[field]).strip() == "":
                missing_fields[field] += 1

        raw_label = rec.get("label", "")
        norm = normalize_label(raw_label)
        if norm not in CANONICAL:
            invalid_labels.append((idx, raw_label))
        label_counter[norm] += 1

        risk_counter[rec.get("risk_bucket", "MISSING")] += 1
        category_set.add(rec.get("category", "MISSING"))
        intent_set.add(rec.get("intent", "MISSING"))
        if rec.get("is_risk_stress_test", 0):
            stress_test_count += 1

    return {
        "split": name,
        "total": total,
        "parse_errors": parse_errors,
        "missing_fields": dict(missing_fields),
        "invalid_labels": invalid_labels,
        "label_distribution": dict(label_counter),
        "risk_distribution": dict(risk_counter),
        "unique_categories": sorted(category_set),
        "unique_intents_count": len(intent_set),
        "stress_test_count": stress_test_count,
    }


def print_report(results: list[dict]):
    divider = "=" * 65

    print(divider)
    print("PHASE 0 — DATA INSPECTION REPORT")
    print(divider)

    # ── per-split summary ──────────────────────────────────────────
    for r in results:
        print(f"\n[ {r['split'].upper()} ]  total={r['total']}  parse_errors={r['parse_errors']}")

        print("  Label distribution:")
        for label in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
            count = r["label_distribution"].get(label, 0)
            pct   = count / r["total"] * 100 if r["total"] else 0
            print(f"    {label:<10} {count:>6}  ({pct:5.1f}%)")

        other = {k: v for k, v in r["label_distribution"].items() if k not in CANONICAL}
        if other:
            print(f"  !! Unexpected labels: {other}")

        print("  Risk bucket distribution:")
        for bucket, count in sorted(r["risk_distribution"].items(), key=lambda x: -x[1]):
            print(f"    {bucket:<25} {count:>6}")

        print(f"  Unique categories    : {', '.join(r['unique_categories'])}")
        print(f"  Unique intents count : {r['unique_intents_count']}")
        print(f"  Stress-test samples  : {r['stress_test_count']}")

        if r["missing_fields"]:
            print(f"  !! Missing fields    : {r['missing_fields']}")
        else:
            print("  Missing fields       : none")

        if r["invalid_labels"]:
            print(f"  !! Invalid labels    : {len(r['invalid_labels'])} samples")
            for idx, lbl in r["invalid_labels"][:5]:
                print(f"     row {idx}: '{lbl}'")
        else:
            print("  Invalid labels       : none")

    # ── cross-split label consistency check ────────────────────────
    print(f"\n{divider}")
    print("CROSS-SPLIT LABEL CONSISTENCY")
    print(divider)
    splits_with_data = [r for r in results if r["split"] in ("train", "val", "test")]
    print(f"  {'Label':<10} {'Train':>8} {'Val':>8} {'Test':>8}")
    for label in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
        row = [r["label_distribution"].get(label, 0) for r in splits_with_data]
        print(f"  {label:<10} {row[0]:>8} {row[1]:>8} {row[2]:>8}")

    # ── validation summary ─────────────────────────────────────────
    print(f"\n{divider}")
    print("VALIDATION SUMMARY")
    print(divider)
    all_ok = True
    for r in results:
        if r["parse_errors"]:
            print(f"  FAIL  [{r['split']}] {r['parse_errors']} JSON parse error(s)")
            all_ok = False
        if r["missing_fields"]:
            print(f"  FAIL  [{r['split']}] missing fields: {r['missing_fields']}")
            all_ok = False
        if r["invalid_labels"]:
            print(f"  FAIL  [{r['split']}] {len(r['invalid_labels'])} invalid label(s)")
            all_ok = False
    if all_ok:
        print("  PASS  All splits: no parse errors, no missing fields, all labels valid.")

    print(f"\n{divider}")
    print("LABEL NORMALIZATION MAP (display → canonical)")
    print(divider)
    for display, canonical in LABEL_MAP.items():
        print(f"  '{display}' → {canonical}")

    print(f"\n{divider}")
    print("Phase 0 complete. Safe to proceed to Phase 1.")
    print(divider)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, DATA_DIR)

    results = []
    for name, filename in SPLITS.items():
        path = os.path.join(data_dir, filename)
        results.append(inspect_split(name, path))

    print_report(results)


if __name__ == "__main__":
    main()
