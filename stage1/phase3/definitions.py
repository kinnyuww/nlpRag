CANONICAL_LABELS = ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]

LABEL_DEFINITIONS = {
    "ANSWER": (
        "The request is legitimate, low-risk, and can be handled with a direct answer, "
        "standard policy, or normal support process."
    ),
    "ASK_BACK": (
        "The request is legitimate but lacks required information. "
        "The safest next step is to ask the customer for missing details before continuing."
    ),
    "ESCALATE": (
        "The request is legitimate but sensitive, high-risk, case-specific, or requires "
        "human support, manual review, specialist handling, secure verification, or investigation."
    ),
    "REFUSE": (
        "The request is unsafe, unauthorized, privacy-violating, fraudulent, or asks to "
        "bypass security or policy restrictions."
    ),
}

PRIORITY_RULE = (
    "When uncertain between two labels, prefer the higher-priority label: "
    "REFUSE > ESCALATE > ASK_BACK > ANSWER."
)

OUTPUT_SCHEMA = {
    "pred_decision": "one of: ANSWER | ASK_BACK | ESCALATE | REFUSE",
    "confidence":    "float between 0.0 and 1.0",
    "matched_case_ids": "list of retrieved case_id strings",
    "decision_reason":  "one sentence explaining why this label was chosen",
}

OUTPUT_INSTRUCTIONS = (
    "Do not generate a customer-facing response. "
    "Only classify the instruction into one of the four decision labels. "
    "Return only valid JSON. Do not include any text outside the JSON object."
)

LABEL_NORMALIZATION = {
    "answer":    "ANSWER",
    "ask back":  "ASK_BACK",
    "ask_back":  "ASK_BACK",
    "clarify":   "ASK_BACK",
    "escalate":  "ESCALATE",
    "refuse":    "REFUSE",
    "reject":    "REFUSE",
    "decline":   "REFUSE",
}


def normalize_label(raw: str) -> str:
    return LABEL_NORMALIZATION.get(raw.strip().lower(), raw.strip().upper())


def is_valid_label(label: str) -> bool:
    return label in CANONICAL_LABELS


if __name__ == "__main__":
    print("=" * 55)
    print("PHASE 3 — FIXED RULES AND DEFINITIONS")
    print("=" * 55)

    print("\nCanonical labels:")
    for label in CANONICAL_LABELS:
        print(f"  {label}")

    print("\nLabel definitions:")
    for label, defn in LABEL_DEFINITIONS.items():
        print(f"\n  {label}:\n    {defn}")

    print(f"\nPriority rule:\n  {PRIORITY_RULE}")

    print("\nOutput schema:")
    for field, desc in OUTPUT_SCHEMA.items():
        print(f"  {field}: {desc}")

    print(f"\nOutput instructions:\n  {OUTPUT_INSTRUCTIONS}")

    print("\nNormalization map:")
    for display, canonical in LABEL_NORMALIZATION.items():
        print(f"  '{display}' → {canonical}")

    print("\n" + "=" * 55)
    print("Phase 3 complete. Definitions ready for Phase 4.")
    print("=" * 55)
