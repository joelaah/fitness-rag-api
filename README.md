# fitness-rag-api

Two-stage Retrieval-Augmented Generation (RAG) and deterministic sports-math backend powering PulseFit AI. Built with FastAPI, Qdrant Cloud HNSW vector indexing, Google GenAI embeddings, and Cohere cross-encoder reranking.

- Web client: [https://joelaah.github.io/fitness_app/](https://joelaah.github.io/fitness_app/)
- Frontend repository: [https://github.com/joelaah/fitness_app](https://github.com/joelaah/fitness_app)
- API endpoint: `https://fitness-rag-api.onrender.com`

---

## Pipeline Architecture

1. **Vector Database**: Qdrant Cloud AWS cluster, `documents` collection, Cosine Distance, 768-dim HNSW graph index.
2. **Asymmetric Embedding**:
   - Ingestion: `task_type="RETRIEVAL_DOCUMENT"` with Google `gemini-embedding-2`.
   - Querying: `task_type="RETRIEVAL_QUERY"` with Google `gemini-embedding-2`.
3. **Chunking Strategy**: Semantic paragraph-aware chunking with 600-char target window and 60-char sliding overlap.
4. **Two-Stage Retrieval & Reranking**:
   - **Stage 1 (Recall)**: Top-25 candidates via Qdrant HNSW ANN search.
   - **Stage 2 (Precision)**: Cohere Cross-Encoder (`rerank-v3.5`) cross-attention scoring selects the top 3 chunks (`RERANK_TOP_N=3`), falling back to the top 3 Qdrant hits if Cohere fails.
5. **Deterministic Arithmetic Guardrails**:
   - Tonnage volume, set/rep totals, 6-group muscle distribution, Shannon volume balance score, progressive overload, BMR/TDEE/1RM/MET metrics, and Atwater macro estimates are computed deterministically in Python (`fitness_math.py`, `api.py`, `nutrition_router.py`) prior to Gemini generation (`temperature=0.2`).
6. **Structured Output**: Pydantic `RecommendationResponse` schema validation guaranteeing contract adherence (with schema-free fallback if structured output fails).

---

## Schema Drift & 4-Tier Fallback Architecture

- **Embedding & Retrieval Fallback (`retrieve.py`, `ingest.py`)**: Uses `gemini-embedding-2` with `output_dimensionality=768` (`EMBEDDING_DIMS = 768`) to match Qdrant Cloud's cosine collection; Stage 1 fetches top-25 Qdrant cosine candidates and Stage 2 reranks with Cohere `rerank-v3.5` (`top_n=3`), falling back to the top 3 Qdrant cosine hits if Cohere fails.
- **Tier 1 — Grammar-Constrained `response_schema`**: Calls `gemini-2.5-flash` (`temperature=0.2`) with `response_mime_type="application/json"` and `response_schema=LLMRecommendationOutput` (`generate.py`, `api.py`).
- **Tier 2 — Schema-Free Retry & Model Cascade**: On `response_schema` failure, strips `response_schema` and retries JSON generation, cascading through `FALLBACK_MODELS` (`gemini-2.5-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`, `gemini-flash-latest`) with `_clean_json_output` unwrapping.
- **Tier 3 — `AliasChoices` & Null Coercion**: Pydantic v2 models (`SingleRecommendation`, `NextWorkout`, `LLMRecommendationOutput`, `RecommendationResponse`) absorb schema drift via `AliasChoices` (e.g., `suggestions`, `routine`, `movements`) and `@field_validator(..., mode="before")` null coercion; corrupted cached rows trigger regeneration.
- **Tier 4 — Deterministic Fallback**: If all LLM retries fail, `_build_fallback_recommendations(stats)` returns a schema-valid HTTP 200 payload grounded in `recently_untrained_muscle_groups` (`pipeline_source="fallback"`).

---

## Razorpay Split Payment & Idempotency Router (`/payments`)

The API exposes an idempotent payment router (`payment_router.py` mounted at `/payments`):

| Method | Endpoint | Description | Security & Invariants |
|---|---|---|---|
| `GET` | `/payments/config` | Returns active public config | Exposes `razorpay_key_id`, currency (`INR`), platform fee % |
| `POST` | `/payments/create-order` | Creates idempotent Razorpay split order | Single-instance in-memory lock + Postgres `23505` handler, AES-256-GCM metadata encryption at rest |
| `POST` | `/payments/verify` | Verifies client checkout signature | Constant-time `hmac.compare_digest` checking, transitions state to `captured` |
| `POST` | `/payments/webhook` | Receives Razorpay webhook events | Validates `X-Razorpay-Signature` against webhook secret, processes captures & refunds |
| `GET` | `/payments/history` | Multi-tenant transaction history | Strictly isolated to authenticated user/trainer via Supabase JWT |

- **Idempotent Order Creation (Single-Instance + DB Constraint)**: Duplicate requests with matching `idempotency_key` replay the stored order via an in-memory lock manager backed by Postgres `UNIQUE (idempotency_key)` (`23505`) handling without calling the gateway again.
- **Automated Test Coverage**: **108/108** unit tests passing in `tests/` (verified locally: `108 passed, 6 warnings in 22.92s`; `test_fitness_math.py`: 35, `test_fitness_math_edge_cases.py`: 25, `test_math_guardrails.py`: 15, `test_nutrition_router.py`: 14, `test_rag_pipeline.py`: 6, `test_schema_drift_and_fallback.py`: 13) using mocked external clients; `scripts/test_pipeline_verification.py` targets a live local `:8000` server. In the frontend repo (`fitness_app`), **199 passed, 1 skipped** in GitHub Actions CI (`200` passed locally with `supabase_schema.sql`), and **677/677** Dart tests documented in `TEST_READY.md` across 59 files (`656` static `test()`/`testWidgets()` blocks).

## Local Setup

```bash
# 1. Clone repo
git clone https://github.com/joelaah/fitness-rag-api.git
cd fitness-rag-api

# 2. Setup virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Configure environment (.env)
GEMINI_API_KEY=your_gemini_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_key
COHERE_API_KEY=your_cohere_key

# 5. Run server
uvicorn api:app --reload --port 8000
```

---

## Author

**Joel Lalruatkima**  
- **GitHub:** [@joelaah](https://github.com/joelaah)  
- **Email:** [joelapachuau64@gmail.com](mailto:joelapachuau64@gmail.com)
