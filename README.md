# Engineering Knowledge Intelligence Platform

An engineering-focused Retrieval-Augmented Generation (RAG) system for retrieving information from technical documentation and generating answers grounded in relevant source material.

The project focuses on building and evaluating the retrieval pipeline before integrating language-model-based answer generation.

## Current Implementation

The current implementation focuses on dense information retrieval using the BEIR TREC-COVID dataset.

Implemented components:

- Document and query loading from JSONL files.
- Text embedding generation using Sentence Transformers.
- 384-dimensional embeddings using `all-MiniLM-L6-v2`.
- Embedding normalization for cosine-similarity-based retrieval.
- Exact nearest-neighbour search using FAISS `IndexFlatIP`.
- Approximate nearest-neighbour search using FAISS HNSW in earlier experiments.
- Persistent storage of document embeddings and FAISS indexes.
- Query embedding and top-K document retrieval.
- Retrieval evaluation using relevance judgments (qrels).
- Evaluation metrics including Precision@5, Recall@5, MRR@5 and nDCG@5.
- Retrieval latency measurement, including P50 and P95.

## Dataset

**BEIR TREC-COVID**

The project uses the TREC-COVID dataset to evaluate retrieval against a real information-retrieval benchmark.

| Dataset component | Size |
|---|---:|
| Corpus | 171,332 documents |
| Queries | 50 |
| Qrels | 66,336 relevance records |
| Indexed corpus subset | 50,000 documents |
| Embedding dimensions | 384 |

The current experiment indexes a subset of 50,000 documents rather than the entire corpus.

## Retrieval Pipeline

```text
Documents
    |
    v
Text Extraction
    |
    v
Sentence Transformer
    |
    v
Document Embeddings
    |
    v
FAISS Index
    |
    v
Query
    |
    v
Query Embedding
    |
    v
Similarity Search
    |
    v
Top-K Retrieved Documents
    |
    v
Relevance Evaluation using Qrels
```

Document embeddings and the FAISS index are saved locally and reused across executions, avoiding unnecessary re-embedding and index construction.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector indexing and similarity search |
| NumPy | Numerical operations and embedding storage |
| BEIR TREC-COVID | Retrieval benchmark dataset |

## Repository Structure

```text
RAG/
├── app/
│   └── real_dataset_experiment.py
├── data/
│   ├── trec-covid/
│   └── processed/
│       ├── document_embeddings.npy
│       └── faiss_index.bin
├── requirements.txt
├── .gitignore
└── README.md
```

Dataset files and generated artifacts are excluded from Git.

## Project Status

The current focus is retrieval implementation and evaluation.

The retrieval pipeline is being developed incrementally, with each component implemented and evaluated before moving to the next stage.

