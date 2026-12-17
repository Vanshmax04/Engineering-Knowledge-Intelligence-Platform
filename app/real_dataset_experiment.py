"""Run the TREC-COVID semantic retrieval experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "trec-covid" / "trec-covid"
PROCESSED_DIR = ROOT / "data" / "processed"
CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
QUERIES_PATH = DATASET_DIR / "queries.jsonl"
QRELS_PATH = DATASET_DIR / "qrels" / "test.tsv"
EMBEDDINGS_PATH = PROCESSED_DIR / "document_embeddings.npy"
INDEX_PATH = PROCESSED_DIR / "faiss_index.bin"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DOCUMENT_LIMIT = 50_000
QUERY_LIMIT = 50
TOP_K = 5


def _read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_documents() -> Tuple[List[str], List[str]]:
    """Load the first 50,000 BEIR corpus documents in source order."""
    records = _read_jsonl(CORPUS_PATH)[:DOCUMENT_LIMIT]
    document_ids: List[str] = []
    document_texts: List[str] = []
    for record in records:
        document_ids.append(str(record["_id"]))
        title = (record.get("title") or "").strip()
        text = (record.get("text") or "").strip()
        document_texts.append(" ".join(part for part in (title, text) if part))
    return document_ids, document_texts


def load_queries() -> Tuple[List[str], List[str]]:
    """Load the 50 TREC-COVID queries in source order."""
    records = _read_jsonl(QUERIES_PATH)[:QUERY_LIMIT]
    return [str(record["_id"]) for record in records], [record["text"] for record in records]


def load_qrels() -> Dict[str, Dict[str, int]]:
    """Return query/document relevance grades from the BEIR test qrels."""
    qrels: Dict[str, Dict[str, int]] = {}
    with QRELS_PATH.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        expected_columns = {"query-id", "corpus-id", "score"}
        if not expected_columns.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected qrels/test.tsv columns")
        for row in reader:
            query_id = str(row["query-id"])
            document_id = str(row["corpus-id"])
            grade = int(row["score"])
            qrels.setdefault(query_id, {})[document_id] = grade
    return qrels


def load_or_build_index(
    document_texts: List[str], model: SentenceTransformer
) -> Tuple[np.ndarray, faiss.Index]:
    """Load saved vectors and index, or create and save them on the first run."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    embeddings_exist = EMBEDDINGS_PATH.exists()
    index_exists = INDEX_PATH.exists()

    if embeddings_exist != index_exists:
        raise RuntimeError(
            "Only one retrieval artifact exists. Restore both artifacts together "
            "or move the incomplete artifact aside before rebuilding."
        )

    if embeddings_exist and index_exists:
        embeddings = np.load(EMBEDDINGS_PATH)
        index = faiss.read_index(str(INDEX_PATH))
        if embeddings.ndim != 2 or embeddings.shape[0] != len(document_texts):
            raise ValueError("Saved embeddings do not match the first 50,000 documents")
        if index.ntotal != len(document_texts) or index.d != embeddings.shape[1]:
            raise ValueError("Saved FAISS index does not match the saved embeddings")
        return np.ascontiguousarray(embeddings, dtype=np.float32), index

    embeddings = model.encode(
        document_texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    np.save(EMBEDDINGS_PATH, embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    return embeddings, index


def ndcg_at_5(retrieved_ids: List[str], judgments: Dict[str, int]) -> float:
    """Compute graded nDCG@5 using the positive qrels grades as gains."""
    retrieved_grades = [max(judgments.get(document_id, 0), 0) for document_id in retrieved_ids[:TOP_K]]
    ideal_grades = sorted((grade for grade in judgments.values() if grade > 0), reverse=True)[:TOP_K]

    def dcg(grades: List[int]) -> float:
        return sum(
            (2**grade - 1) / np.log2(rank + 1)
            for rank, grade in enumerate(grades, start=1)
        )

    ideal_dcg = dcg(ideal_grades)
    if ideal_dcg == 0.0:
        return 0.0
    return float(dcg(retrieved_grades) / ideal_dcg)


def evaluate_at_5(
    query_ids: List[str],
    query_texts: List[str],
    document_ids: List[str],
    model: SentenceTransformer,
    index: faiss.Index,
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    """Compute macro Precision@5, Recall@5, MRR@5, and graded nDCG@5.

    Precision uses only retrieved documents with a qrels judgment in its
    denominator. A judgment is relevant when its qrels grade is greater than
    zero. Recall uses all positive-grade qrels for each query as its denominator.
    Queries with no judged retrieved documents or no relevant qrels contribute
    zero to the corresponding macro average.
    nDCG@5 uses gain 2**grade - 1 for positive qrels grades and ideal ranking
    over all positive qrels for the query.
    """
    query_embeddings = model.encode(
        query_texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)
    _, result_indices = index.search(query_embeddings, min(TOP_K, index.ntotal))

    document_id_array = np.asarray(document_ids, dtype=object)
    precision_scores: List[float] = []
    recall_scores: List[float] = []
    reciprocal_ranks: List[float] = []
    ndcg_scores: List[float] = []

    for query_id, ranked_indices in zip(query_ids, result_indices):
        judgments = qrels.get(query_id, {})
        relevant_ids = {doc_id for doc_id, grade in judgments.items() if grade > 0}
        retrieved_ids = [str(document_id_array[i]) for i in ranked_indices if i >= 0]

        judged_retrieved = [doc_id for doc_id in retrieved_ids if doc_id in judgments]
        relevant_retrieved = [doc_id for doc_id in retrieved_ids if judgments.get(doc_id, 0) > 0]

        precision_scores.append(
            len(relevant_retrieved) / len(judged_retrieved) if judged_retrieved else 0.0
        )
        recall_scores.append(
            len(relevant_retrieved) / len(relevant_ids) if relevant_ids else 0.0
        )

        reciprocal_rank = 0.0
        for rank, document_id in enumerate(retrieved_ids, start=1):
            if judgments.get(document_id, 0) > 0:
                reciprocal_rank = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal_rank)
        ndcg_scores.append(ndcg_at_5(retrieved_ids, judgments))

    return {
        "Precision@5": float(np.mean(precision_scores)),
        "Recall@5": float(np.mean(recall_scores)),
        "MRR@5": float(np.mean(reciprocal_ranks)),
        "nDCG@5": float(np.mean(ndcg_scores)),
    }


def main() -> None:
    for required_path in (CORPUS_PATH, QUERIES_PATH, QRELS_PATH):
        if not required_path.is_file():
            raise FileNotFoundError("Required dataset file not found: {}".format(required_path))

    document_ids, document_texts = load_documents()
    query_ids, query_texts = load_queries()
    qrels = load_qrels()
    if len(document_texts) != DOCUMENT_LIMIT:
        raise ValueError("Expected at least 50,000 corpus documents")
    if len(query_texts) != QUERY_LIMIT:
        raise ValueError("Expected exactly 50 TREC-COVID queries")

    model = SentenceTransformer(MODEL_NAME)
    _, index = load_or_build_index(document_texts, model)
    metrics = evaluate_at_5(
        query_ids, query_texts, document_ids, model, index, qrels
    )
    print("Results over {} queries:".format(len(query_ids)))
    for metric, value in metrics.items():
        print("{}: {:.4f}".format(metric, value))


if __name__ == "__main__":
    main()
