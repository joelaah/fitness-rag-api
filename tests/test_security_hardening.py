"""Targeted security hardening tests for auth gating, error scrubbing, payload guards, and proxy IP parsing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
import auth
import payment_router


def test_environment_production_blocks_allow_dev_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_DEV_TOKENS", "true")

    assert auth.is_production_env() is True
    assert auth.is_dev_auth_enabled() is False
    assert api._is_dev_auth_enabled() is False
    assert payment_router._is_dev_auth_enabled() is False


def test_generic_401_does_not_leak_supabase_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("ALLOW_DEV_TOKENS", raising=False)

    mock_sb = MagicMock()
    mock_sb.auth.get_user.side_effect = RuntimeError("internal-db-secret-dsn-leaked")

    with patch("api.get_supabase_admin", return_value=mock_sb), pytest.raises(HTTPException) as exc_info:
        api.get_current_user_id("Bearer some.jwt.token")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Authentication failed"
    assert "internal-db-secret" not in str(exc_info.value.detail)


def test_malformed_content_length_returns_400() -> None:
    client = TestClient(api.app)
    resp = client.post(
        "/chat",
        content=b'{"message":"hi"}',
        headers={"Content-Type": "application/json", "Content-Length": "not-a-number"},
    )
    assert resp.status_code == 400
    assert "Content-Length" in resp.json()["detail"]


def test_chunked_or_oversized_stream_body_returns_413() -> None:
    client = TestClient(api.app)

    def _large_chunks():
        chunk = b"x" * (64 * 1024)
        for _ in range(10):  # 640 KB > 512 KB cap
            yield chunk

    resp = client.post(
        "/chat",
        content=_large_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_extract_client_ip_ignores_spoofed_leftmost_xff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTED_PROXY_COUNT", "1")
    req = SimpleNamespace(
        headers={"x-forwarded-for": "1.2.3.4, 198.51.100.42"},
        client=SimpleNamespace(host="10.0.0.1"),
    )
    assert auth.extract_client_ip(req) == "198.51.100.42"  # type: ignore[arg-type]

    monkeypatch.setenv("TRUSTED_PROXY_COUNT", "2")
    req2 = SimpleNamespace(
        headers={"x-forwarded-for": "9.9.9.9, 1.2.3.4, 198.51.100.42"},
        client=SimpleNamespace(host="10.0.0.1"),
    )
    assert auth.extract_client_ip(req2) == "1.2.3.4"  # type: ignore[arg-type]

    monkeypatch.setenv("TRUSTED_PROXY_COUNT", "0")
    assert auth.extract_client_ip(req2) == "10.0.0.1"  # type: ignore[arg-type]
