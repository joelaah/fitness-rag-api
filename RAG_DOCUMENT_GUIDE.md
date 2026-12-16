# PulseFit RAG Document Preparation & Ingestion Guide

This guide documents how domain knowledge documents are structured, chunked, and indexed into Qdrant Cloud for the **PulseFit AI** RAG backend (`ingest_fitness_docs.py`, `ingest.py`, and `retrieve.py`).

---

## 1. Current Deployed Ingestion Architecture

- **Source Corpus (`fitness_knowledge/`)**: Curated plain-text (`.txt`) training science files covering hypertrophy, progressive overload, compound movements, nutrition fundamentals, recovery, and injury prevention.
- **Chunking Strategy (`ingest_fitness_docs.py::chunk_document`)**:
  - Splits on blank lines (`\n\n`) with `chunk_size=600` characters and `chunk_overlap=60` characters.
  - Paragraphs longer than 600 chars fall back to overlapping sliding character windows.
- **Asymmetric Embeddings (`ingest.py`)**:
  - Model: `gemini-embedding-2` with `output_dimensionality=768` (`EMBEDDING_DIMS=768`).
  - Document ingestion uses `task_type="RETRIEVAL_DOCUMENT"`; queries in `retrieve.py` use `task_type="RETRIEVAL_QUERY"`.
- **Vector Store & Reranking**:
  - Qdrant Cloud `documents` collection (Cosine distance, 768-dim HNSW index).
  - Stage 1 recalls top `RETRIEVAL_TOP_K=25` chunks; Stage 2 reranks with Cohere `rerank-v3.5` (`RERANK_TOP_N=3`), falling back to top-3 Qdrant hits on error.

---

## 2. Authoring New `fitness_knowledge/*.txt` Documents

1. **Separate Sections with Blank Lines (`\n\n`)**: Because `chunk_document` splits on `\n\n`, place each distinct concept or training rule in a short, self-contained paragraph (<= 600 chars) under a clear heading.
2. **Keep Entities Explicit**: Avoid ambiguous pronouns across paragraphs (e.g., write *"Perform Romanian deadlifts with a neutral spine"* rather than *"Do it with a neutral spine"*), since individual chunks are retrieved independently.
3. **Keep Arithmetic Out of Vector Documents**: Volume tonnage, set/rep totals, 1RM (Epley/Brzycki), BMR/TDEE, and Atwater macro calculations are computed deterministically in `fitness_math.py` and `nutrition_router.py` before prompting—do not rely on prose documents for math.

---

## 3. Running Ingestion & Verification

```bash
# Configure GEMINI_API_KEY, QDRANT_URL, and QDRANT_API_KEY in .env
python ingest_fitness_docs.py

# Run mocked unit & math guardrail suite (no live API calls)
python -m pytest -v

# Optional live smoke check against a running local server on :8000
python scripts/test_pipeline_verification.py
```

---

## 4. Notes on Future Scaling

The current `D:\Rag` baseline uses standard float32 Qdrant vectors (`RETRIEVAL_TOP_K=25`), Cohere `rerank-v3.5` (`RERANK_TOP_N=3`), and synchronous document ingestion via `ingest_fitness_docs.py` (while `ingest.py` provides `AsyncQdrantClient` batch helpers). If scaling beyond tens of thousands of chunks, evaluate Qdrant scalar quantization, payload metadata filtering (e.g., by muscle group or movement category), and parent-child chunk linking.
