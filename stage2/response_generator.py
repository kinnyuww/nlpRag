"""Generate one response record from a routing record."""
import json
import time

from stage2.response_router import route_response_chain
from stage2.response_retriever import retrieve_response_context
from stage2.response_prompts import build_response_prompt
from stage2.response_validator import validate_record

STAGE2_PROMPT_VERSION = "stage2_v2_response_rag"


def _call_with_retry(llm, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def generate_response(
    routing_record: dict,
    llm,
    top_k: int = 4,
) -> dict:
    instruction    = routing_record["instruction"]
    category       = routing_record["category"]
    intent         = routing_record["intent"]
    pred_decision  = routing_record["pred_decision"]
    confidence     = routing_record.get("confidence", 0.0)
    decision_reason = routing_record.get("decision_reason", "")

    response_route = route_response_chain(pred_decision)

    retrieved = retrieve_response_context(
        instruction, category, intent, pred_decision, top_k=top_k
    )

    prompt = build_response_prompt(
        instruction, category, intent,
        pred_decision, confidence, decision_reason,
        retrieved,
    )

    response_json_parse_success = True
    pred_response               = None
    response_strategy           = None
    internal_handoff_summary    = None
    response_error              = None

    try:
        raw = _call_with_retry(llm, prompt)
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        parsed = json.loads(cleaned.strip())

        pred_response            = parsed.get("pred_response", "").strip()
        response_strategy        = parsed.get("response_strategy", "")
        internal_handoff_summary = parsed.get("internal_handoff_summary", None)

    except json.JSONDecodeError as e:
        response_json_parse_success = False
        response_error = f"JSONDecodeError: {e}"
    except Exception as e:
        response_json_parse_success = False
        response_error = str(e)

    record = {
        **{k: routing_record[k] for k in [
            "sample_id", "instruction", "category", "intent",
            "pred_decision", "confidence", "decision_reason",
            "matched_case_ids", "retrieved_case_labels",
        ]},
        "response_route":                  response_route,
        "retrieved_response_doc_ids":      [r["case_id"] for r in retrieved],
        "retrieved_response_context_preview": (
            retrieved[0]["response"][:200] if retrieved else ""
        ),
        "pred_response":                   pred_response,
        "response_strategy":               response_strategy,
        "internal_handoff_summary":        internal_handoff_summary,
        "response_json_parse_success":     response_json_parse_success,
        "response_error":                  response_error,
        "response_validation_passed":      False,
        "response_validation_flags":       [],
        "stage2_model":                    "deepseek-v4-flash",
        "stage2_prompt_version":           STAGE2_PROMPT_VERSION,
        "stage2_retrieval_top_k":          top_k,
    }

    if response_json_parse_success and pred_response:
        validate_record(record)

    return record
