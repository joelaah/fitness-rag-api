"""
RAG Generation Module
=====================
Generates a final answer to the user's query using the google-genai SDK.
The model is configured with temperature=0.0 and a strict system instruction
that constrains it to answer *only* from the provided context.  If the answer
is not present in the context, the model must respond with "I do not know".
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Non-retryable client/auth errors that should fail fast instead of burning fallback models.
_NON_RETRYABLE_STATUS_CODES = {400, 401, 403}
_NON_RETRYABLE_MARKERS = (
    "permission_denied",
    "permission denied",
    "unauthenticated",
    "unauthorized",
    "invalid api key",
    "api_key_invalid",
    "api key not valid",
    "invalid_argument",
    "invalid argument",
    "forbidden",
)


def _is_non_retryable_client_error(exc: Exception) -> bool:
    """Return True for auth/config/bad-request errors that fallback models will not fix."""
    if isinstance(exc, (ValueError, TypeError)):
        return True
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _NON_RETRYABLE_STATUS_CODES:
        return True
    msg = str(exc).lower()
    if any(marker in msg for marker in _NON_RETRYABLE_MARKERS):
        return True
    # Check HTTP status codes embedded in SDK error strings (e.g. "401 Unauthorized", "HTTP 403")
    for code in ("400", "401", "403"):
        if f" {code} " in f" {msg} " or msg.startswith(f"{code}:") or msg.startswith(f"{code} "):
            return True
    return False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GENERATION_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a strict question-answering assistant. "
    "You must answer the user's question using ONLY the provided context. "
    "Do not use any prior knowledge or information outside of the context. "
    "If the answer cannot be found in the provided context, you must respond "
    "with exactly: 'I do not know'. "
    "Do not speculate, infer, or hallucinate any information beyond what is "
    "explicitly stated in the context."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Client helper
# ---------------------------------------------------------------------------


def init_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    """Return an authenticated Google GenAI client."""
    key = api_key or GEMINI_API_KEY
    if not key:
        raise ValueError("GEMINI_API_KEY is not set. Please check your .env file.")
    return genai.Client(api_key=key)


# ---------------------------------------------------------------------------
# Generation function
# ---------------------------------------------------------------------------


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]

def generate_answer(
    query: str,
    context: str,
    gemini: Optional[genai.Client] = None,
    model: str = GENERATION_MODEL,
    temperature: float = 0.0,
    system_instruction: str = SYSTEM_INSTRUCTION,
    history: Optional[list] = None,
    response_mime_type: Optional[str] = None,
    response_schema: Optional[Any] = None,
) -> str:
    """
    Generate a grounded answer to a user query using retrieved context.

    The model receives a strict system instruction that forbids it from using
    any knowledge outside the provided context.  If the context does not
    contain the answer, the model must reply with "I do not know".

    Args:
        query:              The user's original natural-language question.
        context:            Concatenated text retrieved from the vector store.
        gemini:             Authenticated GenAI client (lazily initialised if
                            omitted).
        model:              Gemini model to use for generation
                            (default: "gemini-3.5-flash-lite").
        temperature:        Sampling temperature (default: 0.0 for
                            deterministic output).
        system_instruction: System prompt that constrains the model behaviour.
        history:            Optional list of prior chat turns (ChatMessage or dict).
        response_mime_type: Optional MIME type for structured response (e.g. "application/json").
        response_schema:    Optional Pydantic schema or type to constrain the output.

    Returns:
        The model's generated answer as a plain-text string.
    """
    if gemini is None:
        gemini = init_gemini_client()

    # Build the user prompt with the context and query clearly separated
    user_prompt = (
        f"Context:\n"
        f"---\n"
        f"{context}\n"
        f"---\n\n"
        f"Question: {query}"
    )

    contents: Any = user_prompt
    if history:
        raw_turns: list[tuple[str, str]] = []
        for msg in history:
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "user")
            model_role = "model" if role in ("assistant", "model") else "user"
            content_text = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else str(msg))
            if content_text and str(content_text).strip():
                raw_turns.append((model_role, str(content_text).strip()))

        # Google GenAI requires:
        # 1. The first content turn MUST have role 'user' (drop leading assistant/welcome messages).
        while raw_turns and raw_turns[0][0] == "model":
            raw_turns.pop(0)

        # 2. Alternating roles (merge consecutive turns of same role)
        merged_turns: list[tuple[str, str]] = []
        for r, t in raw_turns:
            if merged_turns and merged_turns[-1][0] == r:
                merged_turns[-1] = (r, merged_turns[-1][1] + "\n\n" + t)
            else:
                merged_turns.append((r, t))

        # 3. If prior history ended with 'user', remove it so user_prompt is the active turn
        if merged_turns and merged_turns[-1][0] == "user":
            merged_turns.pop()

        if merged_turns:
            msg_contents: list[types.Content] = []
            for r, t in merged_turns:
                msg_contents.append(
                    types.Content(
                        role=r,
                        parts=[types.Part.from_text(text=t)],
                    )
                )
            msg_contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_prompt)],
                )
            )
            contents = msg_contents

    models_to_try = [model]
    if model == GENERATION_MODEL:
        for fb in FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

    last_exc = None
    for target_model in models_to_try:
        try:
            log.info(
                "Generating answer with %s (temperature=%.1f)...",
                target_model,
                temperature,
            )
            config_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": temperature,
            }
            if response_mime_type:
                config_kwargs["response_mime_type"] = response_mime_type
            if response_schema is not None:
                config_kwargs["response_schema"] = response_schema

            try:
                response = gemini.models.generate_content(
                    model=target_model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
            except Exception as exc:
                if _is_non_retryable_client_error(exc):
                    log.error(
                        "Non-retryable client/auth error on %s; failing fast: %s",
                        target_model,
                        exc,
                    )
                    raise
                if "response_schema" in config_kwargs:
                    log.warning(
                        "Generation with response_schema failed on %s: %s. Retrying with response_mime_type only...",
                        target_model,
                        exc,
                    )
                    retry_kwargs = dict(config_kwargs)
                    retry_kwargs.pop("response_schema", None)
                    response = gemini.models.generate_content(
                        model=target_model,
                        contents=contents,
                        config=types.GenerateContentConfig(**retry_kwargs),
                    )
                else:
                    raise

            answer = response.text or ""
            log.info("Generation complete (%d chars).", len(answer))
            return answer
        except Exception as exc:
            if _is_non_retryable_client_error(exc):
                log.error(
                    "Non-retryable client/auth error on %s; aborting fallback cascade: %s",
                    target_model,
                    exc,
                )
                raise
            last_exc = exc
            log.warning("Generation attempt failed with %s: %s", target_model, exc)

    if last_exc:
        raise last_exc
    return ""


# ---------------------------------------------------------------------------
# Demo / CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    user_query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What is Qdrant and what language is it written in?"
    )

    # Import the retrieval function to build a full RAG demo
    from retrieve import retrieve

    print(f"\nQuery: {user_query}\n")

    try:
        context = retrieve(user_query)
        print("--- Retrieved Context ---")
        print(context if context else "[No matching documents found]")
        print()

        answer = generate_answer(user_query, context)
        print("--- Generated Answer ---")
        print(answer)
    except Exception as exc:
        print(f"RAG demo ended with: {exc}")
