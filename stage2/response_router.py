VALID_DECISIONS = {"ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"}

CHAIN_MAP = {
    "ANSWER":   "ANSWER_CHAIN",
    "ASK_BACK": "ASK_BACK_CHAIN",
    "ESCALATE": "ESCALATE_CHAIN",
    "REFUSE":   "REFUSE_CHAIN",
}


def route_response_chain(pred_decision: str) -> str:
    return CHAIN_MAP.get(pred_decision, "ROUTE_ERROR")
