"""Short-lived signed tokens for document downloads."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from config import get_settings

_TTL_SECONDS = 300


def create_document_token(document_id: str, user_id: str, tenant_id: str | None) -> str:
    """Return a short-lived HMAC-signed token granting access to one document."""
    payload = {
        "document_id": document_id,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "exp": int(time.time()) + _TTL_SECONDS,
    }
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()

    secret = get_settings().auth_secret_key.encode()
    sig = hmac.new(secret, payload_b64.encode(), digestmod=hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_document_token(token: str) -> dict:
    """Return the payload dict or raise ValueError."""
    try:
        payload_b64, sig = token.rsplit(".", 1)
    except ValueError as exc:
        raise ValueError("Malformed token") from exc

    secret = get_settings().auth_secret_key.encode()
    expected = hmac.new(secret, payload_b64.encode(), digestmod=hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid signature")

    padding = "=" * (-len(payload_b64) % 4)
    payload = json.loads(base64.urlsafe_b64decode(payload_b64 + padding))

    if int(time.time()) > payload["exp"]:
        raise ValueError("Token expired")

    return payload
