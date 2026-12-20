"""Password hashing and JWT session cookies.

The token lives in an httpOnly cookie rather than a header: chat streams use
the browser's native EventSource (frontend/src/hooks/useStreamingChat.js),
which can't attach an Authorization header, but can send cookies via
`withCredentials`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import bcrypt
import jwt
from fastapi import HTTPException, Request

from config import settings
from core.logging_setup import annotate


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def _secret_key() -> str:
    if not settings.SECRET_KEY:
        raise RuntimeError(
            "SECRET_KEY is not set. Generate one with "
            '`python -c "import secrets; print(secrets.token_hex(32))"` '
            "and add it to backend/.env."
        )
    return settings.SECRET_KEY


def create_access_token(user_id: UUID) -> str:
    expire = datetime.now(timezone.utc) + timedelta(days=settings.ACCESS_TOKEN_EXPIRE_DAYS)
    return jwt.encode({"sub": str(user_id), "exp": expire}, _secret_key(), algorithm="HS256")


def decode_access_token(token: str) -> UUID | None:
    try:
        payload = jwt.decode(token, _secret_key(), algorithms=["HS256"])
        return UUID(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None


def get_current_user(request: Request) -> UUID:
    """FastAPI dependency: the authenticated user's id, from the session cookie."""
    token = request.cookies.get(settings.COOKIE_NAME)
    user_id = decode_access_token(token) if token else None
    if user_id is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    annotate(user_id=str(user_id))  # every later log line of this request carries it
    return user_id
