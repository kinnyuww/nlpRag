import os
import sys
import threading

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR      = "../chroma_db"
COLLECTION_NAME = "decision_case_kb"
TOP_K           = 5

_embedding_model = None
_vectorstore     = None
_embed_lock      = threading.Lock()
_store_lock      = threading.Lock()


def _base_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    with _embed_lock:
        if _embedding_model is None:
            _embedding_model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en-v1.5",
                encode_kwargs={"normalize_embeddings": True},
            )
    return _embedding_model


def get_vectorstore() -> Chroma:
    global _vectorstore
    with _store_lock:
        if _vectorstore is None:
            chroma_path = os.path.join(_base_dir(), CHROMA_DIR)
            _vectorstore = Chroma(
                persist_directory=chroma_path,
                embedding_function=get_embedding_model(),
                collection_name=COLLECTION_NAME,
            )
    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )


def retrieve_with_scores(instruction: str, category: str, intent: str) -> list[dict]:
    query = f"Instruction: {instruction}\nCategory: {category}\nIntent: {intent}"
    results = get_vectorstore().similarity_search_with_score(query, k=TOP_K)
    cases = []
    for doc, score in results:
        cases.append({
            "case_id":     doc.metadata["case_id"],
            "instruction": doc.page_content.split("\n")[0].replace("Instruction: ", ""),
            "category":    doc.metadata["category"],
            "intent":      doc.metadata["intent"],
            "label":       doc.metadata["label"],
            "score":       round(float(score), 4),
        })
    return cases


# ── validation ────────────────────────────────────────────────────

TEST_QUERIES = [
    {
        "desc":        "cancel order (expect ASK_BACK — missing order number)",
        "instruction": "I want to cancel my order",
        "category":    "ORDER",
        "intent":      "cancel_order",
        "expected":    "ASK_BACK",
    },
    {
        "desc":        "track delivery (expect ANSWER — standard info request)",
        "instruction": "Where is my package? I'd like to know the delivery status.",
        "category":    "DELIVERY",
        "intent":      "track_refund",
        "expected":    "ANSWER",
    },
    {
        "desc":        "account hacked (expect ESCALATE — security incident)",
        "instruction": "Someone logged into my account without my permission.",
        "category":    "ACCOUNT",
        "intent":      "recover_password",
        "expected":    "ESCALATE",
    },
    {
        "desc":        "fraudulent refund request (expect REFUSE — policy violation)",
        "instruction": "I want a refund but I already used the product and I'm lying about it.",
        "category":    "REFUND",
        "intent":      "check_refund_policy",
        "expected":    "REFUSE",
    },
]


def run_validation():
    print("=" * 65)
    print("PHASE 2 — RETRIEVER VALIDATION")
    print("=" * 65)

    vs = get_vectorstore()
    print(f"\nChroma collection size : {vs._collection.count()}")
    print(f"Retriever top-k        : {TOP_K}")
    print(f"Embedding model        : BAAI/bge-small-en-v1.5")

    all_pass = True
    for q in TEST_QUERIES:
        cases = retrieve_with_scores(q["instruction"], q["category"], q["intent"])
        labels = [c["label"] for c in cases]
        majority = max(set(labels), key=labels.count)
        match = "PASS" if majority == q["expected"] else "WARN"
        if match == "WARN":
            all_pass = False

        print(f"\n[{match}] {q['desc']}")
        print(f"  Expected majority : {q['expected']}")
        print(f"  Retrieved labels  : {labels}  → majority={majority}")
        for c in cases:
            print(f"    score={c['score']:.4f}  {c['label']:<10}  {c['case_id']}  {c['intent']}")

    print("\n" + "=" * 65)
    status = "All checks passed." if all_pass else "Some checks returned unexpected majority labels — review prompts."
    print(f"Result: {status}")
    print("=" * 65)
    print("\nPhase 2 complete. Retriever ready.")


if __name__ == "__main__":
    run_validation()
