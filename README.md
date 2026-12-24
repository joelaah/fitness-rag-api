# fitness-rag-api

[![Python CI](https://github.com/joelaah/fitness-rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/joelaah/fitness-rag-api/actions/workflows/ci.yml)

FastAPI two-stage RAG backend with deterministic Python arithmetic guardrails, schema-drift fallbacks, nutrition analysis, and idempotent payment routes for PulseFit AI.

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # set GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY (plus COHERE_API_KEY if used)
uvicorn api:app --reload --port 8000
pytest -q
```

Verified in CI (`Python CI`): `117 passed` (external GenAI, Qdrant, Cohere, and Supabase clients mocked).

## Reliability & Guardrails

- **Pre-LLM deterministic math (`fitness_math.py`, `api.py`, `nutrition_router.py`):** Tonnage, set/rep totals, 6-group muscle distribution, Shannon balance score, BMR/TDEE/1RM/MET metrics, and Atwater macro energy (`calculate_atwater_energy`) are computed in Python before generation (`temperature=0.2`).
- **Two-stage retrieval with rerank fallback (`retrieve.py`):** Locks `EMBEDDING_MODEL = "gemini-embedding-2"` at `EMBEDDING_DIMS = 768`, retrieves `RETRIEVAL_TOP_K = 25` Qdrant cosine hits, reranks with Cohere `rerank-v3.5` to `RERANK_TOP_N = 3`, and falls back to the top 3 Qdrant hits if Cohere fails.
- **Grammar-constrained JSON & model cascade (`generate.py`, `api.py`):** Requests `response_mime_type="application/json"` with `response_schema=LLMRecommendationOutput`; on failure, retries schema-free across `FALLBACK_MODELS` with JSON unwrapping.
- **Tolerant schema-drift parsing (`api.py`):** Pydantic v2 models use `AliasChoices` and `@field_validator(..., mode="before")` null coercion to absorb field-name drift; corrupted cached rows trigger regeneration, and `_build_fallback_recommendations(stats)` returns a schema-valid HTTP 200 payload if all LLM retries fail.
- **Rate limits & payload caps (`api.py`):** In-memory `SlidingWindowRateLimiter` returns HTTP 429 with `Retry-After` (`/chat`: `20/min`, `/recommend`: `10/min`, global IP: `60/min`); request bodies over `512 KB` (`15 MB` on `/nutrition/*`) return HTTP 413.
- **Payment idempotency & auth (`payment_router.py`):** `POST /payments/create-order` serializes retries with `IdempotencyLockManager` plus Postgres `UNIQUE (idempotency_key)` (`23505`). `POST /payments/verify` enforces `Depends(resolve_caller_id)` and constant-time `hmac.compare_digest`.

## Endpoints

Verified active routes from `api.py`, `nutrition_router.py`, and `payment_router.py`:

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata |
| `GET` | `/health` | Health check |
| `POST` | `/recommend` | Two-stage RAG workout recommendation (`RecommendationResponse`) |
| `POST` | `/chat` | Grounded coaching chat (`ChatResponse`) |
| `POST` | `/nutrition/analyze-image` | Meal image macro analysis (`NutritionAnalysisResponse`) |
| `POST` | `/nutrition/log` | Persist meal log |
| `GET` | `/nutrition/today` | Daily macro summary (`NutritionDailySummary`) |
| `GET` | `/payments/config` | Public payment config (key ID, currency, fee %) |
| `POST` | `/payments/create-order` | Idempotent split-order creation |
| `POST` | `/payments/verify` | Auth-guarded HMAC signature verification (`Depends(resolve_caller_id)`) |
| `POST` | `/payments/webhook` | Webhook event handler (`X-Razorpay-Signature`) |
| `GET` | `/payments/history` | Scoped transaction history |

## Known Limitations

- **Single-worker in-memory limits and locks:** `SlidingWindowRateLimiter` and `IdempotencyLockManager` live in process memory and assume a single `uvicorn` worker; horizontal scaling requires Redis or Postgres-backed coordination.
- **Offline dev secret defaults in `payment_router.py`:** Ephemeral runtime dev secrets (`secrets.token_hex` / `token_urlsafe` / `token_bytes`) are gated to explicit local/test mode (`ENVIRONMENT` / `APP_ENV` in `dev`, `development`, `local`, `test`, `testing`, or `PYTEST_CURRENT_TEST` without production/Render flags) and fail closed with `RuntimeError` when unset in production.
- **Incomplete `.env.example`:** Optional integrations (`COHERE_API_KEY`, `SUPABASE_*`, `RAZORPAY_*`, `TRUSTED_PROXY_COUNT`) are documented as commented entries in `.env.example` and must be enabled as needed.
- **Live script requires running server:** `scripts/test_pipeline_verification.py` hits a live local `:8000` server and is separate from the mocked `pytest` suite.

## Verification

- **Executed pytest (`pytest tests/`):** `117 passed` (`test_fitness_math.py`: 35, `test_fitness_math_edge_cases.py`: 25, `test_math_guardrails.py`: 15, `test_nutrition_router.py`: 14, `test_rag_pipeline.py`: 8, `test_schema_drift_and_fallback.py`: 13, `test_payment_secrets_fail_closed.py`: 2, `test_security_hardening.py`: 5).
- **CI workflow:** `.github/workflows/ci.yml` (`Python CI`) runs on push to `main`.
- **Companion client:** [joelaah/fitness_app](https://github.com/joelaah/fitness_app) · Live web app: [joelaah.github.io/fitness_app](https://joelaah.github.io/fitness_app/).
