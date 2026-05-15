"""
Build response_chroma_db from train.jsonl.
page_content : instruction + category + intent  (for similarity search)
metadata      : case_id, label, category, intent, response
"""
import json
import os
import shutil
import time
from collections import Counter

from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

BASE               = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TRAIN_PATH = os.path.join(BASE, "dataset_split/dataset_split/train.jsonl")
DEFAULT_CHROMA_DIR = os.path.join(BASE, "response_chroma_db")
COLLECTION_NAME    = "response_case_kb"

LABEL_MAP = {
    "answer":   "ANSWER",
    "ask back": "ASK_BACK",
    "escalate": "ESCALATE",
    "refuse":   "REFUSE",
}


def _normalize_label(raw: str) -> str:
    return LABEL_MAP.get(raw.strip().lower(), raw.strip().upper())


def load_response_documents(path: str) -> list[Document]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec      = json.loads(line)
            response = rec.get("response", "").strip()
            if not response:
                continue
            label   = _normalize_label(rec["label"])
            case_id = f"train_{i:06d}"
            docs.append(Document(
                page_content=(
                    f"Instruction: {rec['instruction']}\n"
                    f"Category: {rec['category']}\n"
                    f"Intent: {rec['intent']}"
                ),
                metadata={
                    "case_id":  case_id,
                    "label":    label,
                    "category": rec["category"],
                    "intent":   rec["intent"],
                    "response": response,
                },
            ))
    return docs


def build_response_kb(
    train_path: str = DEFAULT_TRAIN_PATH,
    chroma_dir: str = DEFAULT_CHROMA_DIR,
    force_rebuild: bool = False,
) -> tuple:
    if os.path.exists(chroma_dir) and not force_rebuild:
        print(f"Response KB already exists at {chroma_dir} — skipping rebuild.")
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            encode_kwargs={"normalize_embeddings": True},
        )
        vs = Chroma(
            persist_directory=chroma_dir,
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
        )
        count = vs._collection.count()
        summary = {
            "total_docs":         count,
            "label_distribution": {},
            "embedding_model":    "BAAI/bge-small-en-v1.5",
            "collection_name":    COLLECTION_NAME,
            "persist_dir":        chroma_dir,
            "rebuilt":            False,
        }
        return vs, summary

    if os.path.exists(chroma_dir):
        shutil.rmtree(chroma_dir)

    print("Loading train documents for Response KB ...")
    docs = load_response_documents(train_path)
    label_counts = Counter(d.metadata["label"] for d in docs)
    print(f"  Loaded {len(docs)} documents")
    for lbl in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
        print(f"    {lbl:<10} {label_counts.get(lbl, 0):>6}")

    print("\nLoading embedding model ...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"Building Response Chroma KB → {chroma_dir}")
    t0 = time.time()
    vs = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        persist_directory=chroma_dir,
        collection_name=COLLECTION_NAME,
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  ({vs._collection.count()} docs)")

    summary = {
        "total_docs":         vs._collection.count(),
        "label_distribution": {k: label_counts.get(k, 0) for k in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]},
        "embedding_model":    "BAAI/bge-small-en-v1.5",
        "collection_name":    COLLECTION_NAME,
        "persist_dir":        chroma_dir,
        "train_path":         train_path,
        "build_time_s":       round(elapsed, 1),
        "rebuilt":            True,
    }
    return vs, summary


if __name__ == "__main__":
    build_response_kb(force_rebuild=True)
