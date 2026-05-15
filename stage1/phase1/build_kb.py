import json
import os
import time
from collections import Counter

from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR  = "../dataset_split/dataset_split"
CHROMA_DIR = "../chroma_db"

LABEL_MAP = {
    "answer":   "ANSWER",
    "ask back": "ASK_BACK",
    "escalate": "ESCALATE",
    "refuse":   "REFUSE",
}


def normalize_label(raw: str) -> str:
    return LABEL_MAP.get(raw.strip().lower(), raw.strip().upper())


def load_train_documents(path: str) -> list[Document]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            case_id = f"train_{i:06d}"
            label   = normalize_label(rec["label"])

            page_content = (
                f"Instruction: {rec['instruction']}\n"
                f"Category: {rec['category']}\n"
                f"Intent: {rec['intent']}"
            )

            metadata = {
                "case_id":  case_id,
                "label":    label,
                "category": rec["category"],
                "intent":   rec["intent"],
            }

            docs.append(Document(page_content=page_content, metadata=metadata))
    return docs


def build_kb():
    base      = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base, DATA_DIR, "train.jsonl")
    chroma_path = os.path.join(base, CHROMA_DIR)

    print("Loading train documents ...")
    docs = load_train_documents(train_path)
    print(f"  Loaded {len(docs)} documents")

    label_counts = Counter(d.metadata["label"] for d in docs)
    print("  Label distribution:")
    for label in ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]:
        print(f"    {label:<10} {label_counts.get(label, 0):>6}")

    print("\nLoading embedding model (BAAI/bge-small-en-v1.5) ...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )
    print("  Embedding model ready")

    print(f"\nBuilding Chroma vector store → {chroma_path}")
    print("  This may take a few minutes for 18,917 documents ...")
    t0 = time.time()

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        persist_directory=chroma_path,
        collection_name="decision_case_kb",
    )

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    count = vectorstore._collection.count()
    print(f"  Chroma collection size: {count}")

    print("\nSanity check — retrieve top-5 for a sample query ...")
    query = "Instruction: I want to cancel my order\nCategory: ORDER\nIntent: cancel_order"
    results = vectorstore.similarity_search_with_score(query, k=5)
    print(f"  Query: {query!r}")
    for rank, (doc, score) in enumerate(results, 1):
        print(f"  [{rank}] score={score:.4f}  label={doc.metadata['label']:<10} "
              f"case={doc.metadata['case_id']}  "
              f"intent={doc.metadata['intent']}")

    print("\nPhase 1 complete. Decision Case KB built and persisted.")
    return vectorstore


if __name__ == "__main__":
    build_kb()
