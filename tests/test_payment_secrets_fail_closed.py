"""Tests verifying payment secrets fail closed outside explicit dev/test mode."""

from __future__ import annotations

import pytest

import payment_router


def _clear_payment_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "RAZORPAY_KEY_ID",
        "RAZORPAY_KEY_SECRET",
        "RAZORPAY_WEBHOOK_SECRET",
        "PAYMENT_METADATA_ENCRYPTION_KEY",
        "APP_ENV",
        "RENDER",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    payment_router._custom_encryption_key = None


def test_payment_secrets_fail_closed_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_payment_env(monkeypatch)

    with pytest.raises(RuntimeError, match="PAYMENT_METADATA_ENCRYPTION_KEY"):
        payment_router.get_payment_encryption_key()

    with pytest.raises(RuntimeError, match="RAZORPAY_KEY_SECRET"):
        payment_router.compute_payment_signature("order_1", "pay_1")

    with pytest.raises(RuntimeError, match="RAZORPAY_WEBHOOK_SECRET"):
        payment_router.compute_webhook_signature(b'{"event":"payment.captured"}')

    with pytest.raises(RuntimeError, match="RAZORPAY_KEY_ID"):
        payment_router.get_payment_config()

    with pytest.raises(RuntimeError, match="RAZORPAY_KEY_ID"):
        payment_router.create_razorpay_split_order(
            amount=100.0,
            trainer_amount=90.0,
            platform_fee=10.0,
        )


def test_payment_secrets_allow_explicit_dev_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_payment_env(monkeypatch)
    monkeypatch.setenv("ENVIRONMENT", "test")

    key = payment_router.get_payment_encryption_key()
    assert len(key) == 32
    assert payment_router.compute_payment_signature("order_1", "pay_1")
    assert payment_router.compute_webhook_signature(b"{}")
    assert payment_router.get_payment_config()["razorpay_key_id"] == payment_router.DEFAULT_RAZORPAY_KEY_ID
