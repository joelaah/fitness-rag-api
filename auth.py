"""Shared authentication, environment-gating, and proxy-aware IP helpers."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import HTTPException, Request, status

_PROD_VALUES = frozenset({"production", "prod"})
_DEV_VALUES = frozenset({"dev", "development", "local", "test", "testing"})
_TRUE_VALUES = frozenset({"1", "true", "yes"})


def is_production_env() -> bool:
    """Return True when running in production or on Render."""
    if os.getenv("RENDER"):
        return True
    app_env = os.getenv("APP_ENV", "").strip().lower()
    environment = os.getenv("ENVIRONMENT", "").strip().lower()
    return app_env in _PROD_VALUES or environment in _PROD_VALUES


def is_dev_auth_enabled() -> bool:
    """Allow local/test bypass tokens only outside production."""
    if is_production_env():
        return False
    if os.getenv("ALLOW_DEV_TOKENS", "").strip().lower() in _TRUE_VALUES:
        return True
    app_env = os.getenv("APP_ENV", "").strip().lower()
    environment = os.getenv("ENVIRONMENT", "").strip().lower()
    return app_env in _DEV_VALUES or environment in _DEV_VALUES


def is_dev_payment_fallback_allowed() -> bool:
    """Allow ephemeral mock payment secrets only in explicit local/test mode."""
    if is_production_env():
        return False
    app_env = os.getenv("APP_ENV", "").strip().lower()
    environment = os.getenv("ENVIRONMENT", "").strip().lower()
    if app_env in _DEV_VALUES or environment in _DEV_VALUES:
        return True
    return bool(os.getenv("PYTEST_CURRENT_TEST"))


def extract_bearer_token(authorization: Optional[str]) -> str:
    """Extract and validate a Bearer token from an Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
    token = authorization[len("Bearer ") :].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Bearer token format",
        )
    return token


def validate_supabase_token(
    client: Any,
    token: str,
    logger: logging.Logger,
) -> str:
    """Validate a JWT against Supabase Auth without leaking internal errors."""
    try:
        user_response = client.auth.get_user(token)
        if user_response and user_response.user:
            return str(user_response.user.id)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Supabase authentication token",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Supabase token validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed",
        ) from exc


def extract_client_ip(request: Request) -> str:
    """Resolve client IP from the right side of X-Forwarded-For using TRUSTED_PROXY_COUNT."""
    raw_count = os.getenv("TRUSTED_PROXY_COUNT", "1").strip()
    try:
        trusted_proxies = max(0, int(raw_count))
    except ValueError:
        trusted_proxies = 1

    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded and trusted_proxies > 0:
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            idx = max(0, len(hops) - trusted_proxies)
            return hops[idx]

    return request.client.host if request.client else "unknown"
