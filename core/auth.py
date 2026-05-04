"""JWT auth helpers shared across routes and ABAC checks."""

from __future__ import annotations

import logging

import httpx
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

from config import get_settings

logger = logging.getLogger(__name__)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="http://localhost:8001/auth/login")
optional_oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="http://localhost:8001/auth/login",
    auto_error=False,
)


def _normalize_user_payload(payload: dict) -> dict:
    """Normalize user-management responses into the shape the app expects."""
    roles = payload.get("roles") or []
    if roles and isinstance(roles[0], dict):
        roles = [role["name"] for role in roles if isinstance(role, dict) and role.get("name")]

    permissions = payload.get("permissions") or []

    normalized = dict(payload)
    normalized["roles"] = roles
    normalized["permissions"] = permissions
    return normalized


def decode_token(token: str) -> dict:
    """Decode and validate a bearer token from user-management."""
    try:
        payload = jwt.decode(
            token,
            get_settings().auth_secret_key,
            algorithms=["HS256"],
        )
        if payload.get("type") != "access":
            raise ValueError("Not an access token")
        return payload
    except (JWTError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """Return the authenticated user, preferring live validation from user-management."""
    try:
        return _normalize_user_payload(decode_token(token))
    except HTTPException:
        settings = get_settings()
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{settings.user_management_url}/users/me",
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=5.0,
                )

            if response.status_code == 401:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired token",
                    headers={"WWW-Authenticate": "Bearer"},
                )

            response.raise_for_status()
            return _normalize_user_payload(response.json())
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Unable to validate token against user-management: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token",
                headers={"WWW-Authenticate": "Bearer"},
            )


def require_permission(permission: str):
    """Return a FastAPI dependency that enforces a permission claim."""

    async def checker(user: dict = Depends(get_current_user)) -> dict:
        if permission not in user.get("permissions", []):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission '{permission}' required",
            )
        return user

    return checker


async def abac_check(
    token: str,
    user_id: str,
    tenant_id: str,
    collection_name: str,
    document_ids: list[str],
    operation: str = "READ",
) -> dict:
    """Call user-management ABAC to determine accessible documents."""
    settings = get_settings()
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{settings.user_management_url}/abac/check",
            json={
                "user_id": user_id,
                "tenant_id": tenant_id,
                "collection_name": collection_name,
                "document_ids": document_ids,
                "operation": operation,
            },
            headers={"Authorization": f"Bearer {token}"},
            timeout=5.0,
        )

    if response.status_code == 403:
        raise HTTPException(status_code=403, detail="ABAC: no access to this collection")

    response.raise_for_status()
    return response.json()
