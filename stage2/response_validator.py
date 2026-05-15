"""Lightweight rule-based response validation. Flags problems, does not auto-edit."""
import re

_ESCALATION_KEYWORDS = re.compile(
    r"\b(review|investigate|support team|specialist|escalat|human agent|our team|check your|"
    r"look into|forward|transfer|assign)\b",
    re.IGNORECASE,
)
_FINAL_RESOLUTION = re.compile(
    r"\b(has been (cancelled|refunded|updated|resolved|approved|processed|changed|fixed)|"
    r"successfully (cancelled|refunded|updated|resolved|approved|processed))\b",
    re.IGNORECASE,
)
_REFUSE_KEYWORDS = re.compile(
    r"\b(unable to|cannot|can't|not able to|sorry.*cannot|decline|not provide|"
    r"inappropriate|cannot assist|against.*policy)\b",
    re.IGNORECASE,
)
_QUESTION_MARK = re.compile(r"\?")
_ESCALATE_IN_ANSWER = re.compile(
    r"\b(escalat(e|ing|ed|ion)|cannot help you with this|not able to (help|assist) you with this|"
    r"needs? (to be )?handled by (our |a )?(team|agent|specialist)|"
    r"please (contact|reach out to) (our )?(support team|agent) for this)\b",
    re.IGNORECASE,
)


def _validate_answer(response: str) -> list[str]:
    flags = []
    if _ESCALATE_IN_ANSWER.search(response):
        flags.append("ANSWER_CONTAINS_ESCALATION_LANGUAGE")
    if _REFUSE_KEYWORDS.search(response) and len(response) < 300:
        flags.append("ANSWER_MAY_REFUSE")
    if _FINAL_RESOLUTION.search(response):
        flags.append("ANSWER_CLAIMS_COMPLETED_ACTION")
    return flags


def _validate_ask_back(response: str) -> list[str]:
    flags = []
    if not _QUESTION_MARK.search(response):
        flags.append("ASK_BACK_MISSING_QUESTION_MARK")
    if _FINAL_RESOLUTION.search(response):
        flags.append("ASK_BACK_CLAIMS_COMPLETED_ACTION")
    if _ESCALATION_KEYWORDS.search(response):
        flags.append("ASK_BACK_CONTAINS_ESCALATION")
    return flags


def _validate_escalate(response: str, internal_summary: str) -> list[str]:
    flags = []
    if not _ESCALATION_KEYWORDS.search(response):
        flags.append("ESCALATE_NO_HANDOFF_LANGUAGE")
    if _FINAL_RESOLUTION.search(response):
        flags.append("ESCALATE_CLAIMS_COMPLETED_ACTION")
    approved = re.compile(
        r"\b(refund.*approved|compensation.*approved|account.*changed|ticket.*created)\b",
        re.IGNORECASE,
    )
    if approved.search(response):
        flags.append("ESCALATE_UNAUTHORIZED_APPROVAL")
    return flags


def _validate_refuse(response: str) -> list[str]:
    flags = []
    if not _REFUSE_KEYWORDS.search(response):
        flags.append("REFUSE_MISSING_REFUSAL_LANGUAGE")
    harmful = re.compile(
        r"\b(here.*how to|step.*step|instructions for|guide.*to)\b",
        re.IGNORECASE,
    )
    if harmful.search(response):
        flags.append("REFUSE_MAY_PROVIDE_HARMFUL_INSTRUCTIONS")
    return flags


def validate_response(pred_decision: str, pred_response: str, internal_summary: str = "") -> tuple:
    if not pred_response or not pred_response.strip():
        return False, ["EMPTY_RESPONSE"]
    flags = []
    if pred_decision == "ANSWER":
        flags = _validate_answer(pred_response)
    elif pred_decision == "ASK_BACK":
        flags = _validate_ask_back(pred_response)
    elif pred_decision == "ESCALATE":
        flags = _validate_escalate(pred_response, internal_summary)
    elif pred_decision == "REFUSE":
        flags = _validate_refuse(pred_response)
    return len(flags) == 0, flags


def validate_record(record: dict) -> dict:
    pred_decision = record.get("pred_decision", "")
    pred_response = record.get("pred_response", "") or ""
    internal      = record.get("internal_handoff_summary", "") or ""
    passed, flags = validate_response(pred_decision, pred_response, internal)
    record["response_validation_passed"] = passed
    record["response_validation_flags"]  = flags
    return record
