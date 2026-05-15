"""
Thread-safe singleton retriever for response_chroma_db.
Filters by label == pred_decision (strong constraint).
"""
import os
import threading
from typing import Optional

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

BASE               = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHROMA_DIR = os.path.join(BASE, "response_chroma_db")
COLLECTION_NAME    = "response_case_kb"

_embedding_model: Optional[object] = None
_vectorstore:     Optional[Chroma] = None
_embed_lock = threading.Lock()
_store_lock = threading.Lock()


def _get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    with _embed_lock:
        if _embedding_model is None:
            _embedding_model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en-v1.5",
                encode_kwargs={"normalize_embeddings": True},
            )
    return _embedding_model


def _get_vectorstore(chroma_dir: str = DEFAULT_CHROMA_DIR) -> Chroma:
    global _vectorstore
    with _store_lock:
        if _vectorstore is None:
            _vectorstore = Chroma(
                persist_directory=chroma_dir,
                collection_name=COLLECTION_NAME,
                embedding_function=_get_embedding_model(),
            )
    return _vectorstore


def retrieve_response_context(
    instruction: str,
    category:    str,
    intent:      str,
    pred_decision: str,
    top_k:       int = 4,
    chroma_dir:  str = DEFAULT_CHROMA_DIR,
) -> list[dict]:
    vs    = _get_vectorstore(chroma_dir)
    query = (
        f"Instruction: {instruction}\n"
        f"Category: {category}\n"
        f"Intent: {intent}"
    )
    results = vs.similarity_search_with_score(
        query,
        k=top_k,
        filter={"label": pred_decision},
    )
    out = []
    for doc, score in results:
        out.append({
            "case_id":  doc.metadata["case_id"],
            "label":    doc.metadata["label"],
            "response": doc.metadata["response"],
            "score":    round(float(score), 4),
        })
    return out
