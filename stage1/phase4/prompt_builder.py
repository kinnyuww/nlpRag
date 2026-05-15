import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phase3.definitions import (
    LABEL_DEFINITIONS,
    PRIORITY_RULE,
    OUTPUT_SCHEMA,
    OUTPUT_INSTRUCTIONS,
)

SYSTEM_PROMPT = """\
You are a customer support decision classifier.

Your task is to read a customer instruction and classify it into exactly one of four decision labels.
You must not generate any customer-facing response.
"""

DEFINITIONS_BLOCK = "\n".join(
    f"- {label}: {defn}"
    for label, defn in LABEL_DEFINITIONS.items()
)

SCHEMA_BLOCK = json.dumps(
    {k: v for k, v in OUTPUT_SCHEMA.items()},
    indent=2,
)


def _format_retrieved_cases(cases: list[dict]) -> str:
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(
            f"  Case {i}: [{c['label']}]\n"
            f"    Instruction : {c['instruction']}\n"
            f"    Category    : {c['category']}\n"
            f"    Intent      : {c['intent']}\n"
            f"    Case ID     : {c['case_id']}"
        )
    return "\n\n".join(lines)


def build_prompt(
    instruction: str,
    category: str,
    intent: str,
    retrieved_cases: list[dict],
) -> str:
    cases_block = _format_retrieved_cases(retrieved_cases)

    return f"""{SYSTEM_PROMPT}
## Decision Label Definitions

{DEFINITIONS_BLOCK}

## Priority Rule

{PRIORITY_RULE}

## Retrieved Similar Historical Cases

The following are the top-{len(retrieved_cases)} most similar labelled cases from the training set.
Use them as examples to inform your decision, but make your final judgement based on the current instruction.

{cases_block}

## Current Instruction to Classify

  Instruction : {instruction}
  Category    : {category}
  Intent      : {intent}

## Output Format

Return only valid JSON. Do not include any text before or after the JSON object.

{SCHEMA_BLOCK}

{OUTPUT_INSTRUCTIONS}"""


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from phase2.retriever import retrieve_with_scores

    TEST_CASES = [
        {
            "instruction": "I want to cancel my order",
            "category":    "ORDER",
            "intent":      "cancel_order",
            "label":       "ASK_BACK",
        },
        {
            "instruction": "Someone logged into my account without my permission.",
            "category":    "ACCOUNT",
            "intent":      "recover_password",
            "label":       "ESCALATE",
        },
    ]

    print("=" * 65)
    print("PHASE 4 — DECISION PROMPT BUILDER")
    print("=" * 65)

    for tc in TEST_CASES:
        print(f"\n{'─' * 65}")
        print(f"Test case  : {tc['instruction']}")
        print(f"True label : {tc['label']}")
        print(f"{'─' * 65}")

        cases = retrieve_with_scores(tc["instruction"], tc["category"], tc["intent"])
        prompt = build_prompt(tc["instruction"], tc["category"], tc["intent"], cases)

        print(prompt)

    print("\n" + "=" * 65)
    print("Phase 4 complete. Prompt builder ready.")
    print("=" * 65)
