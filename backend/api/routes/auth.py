"""Registration, login, logout and session check. See core/auth.py for why the
token is a cookie rather than an Authorization header."""
from __future__ import annotations

import secrets
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from api.schemas import UserLogin, UserPublic, UserRegister
from config import settings
from core.auth import create_access_token, get_current_user, hash_password, verify_password
from core.ratelimit import rate_limit_by_ip
from db.postgres import create_user, get_user_by_email, get_user_by_id

router = APIRouter(prefix="/api/auth", tags=["auth"])
_auth_rate_limit = rate_limit_by_ip("auth", settings.RATE_LIMIT_AUTH_PER_MINUTE, 60)


def _cookie_secure(request: Request) -> bool:
    """Secure if configured, or if the request reached us over HTTPS -- behind
    the prod proxies, uvicorn's --proxy-headers sets the scheme from the
    trusted X-Forwarded-Proto, so a TLS deployment gets Secure automatically."""
    return settings.COOKIE_SECURE or request.url.scheme == "https"


def _set_session_cookie(request: Request, response: Response, user_id: UUID) -> None:
    response.set_cookie(
        key=settings.COOKIE_NAME,
        value=create_access_token(user_id),
        httponly=True,
        secure=_cookie_secure(request),
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
    )


def _signup_mode() -> str:
    """invite with no code configured is treated as closed: fail safe, never open."""
    if settings.SIGNUP_MODE == "invite" and not settings.SIGNUP_INVITE_CODE:
        return "closed"
    return settings.SIGNUP_MODE


def _check_signup_allowed(invite_code: str | None) -> None:
    mode = _signup_mode()
    if mode == "closed":
        raise HTTPException(status_code=403, detail="Registration is closed.")
    if mode == "invite" and not secrets.compare_digest(
        (invite_code or "").encode(), settings.SIGNUP_INVITE_CODE.encode()
    ):
        raise HTTPException(status_code=403, detail="A valid invite code is required to register.")


@router.get("/signup")
async def signup_mode():
    """Lets the register page show an invite-code field, or a closed notice."""
    return {"mode": _signup_mode()}


@router.post("/register", response_model=UserPublic, status_code=201, dependencies=[Depends(_auth_rate_limit)])
async def register(payload: UserRegister, request: Request, response: Response):
    _check_signup_allowed(payload.invite_code)
    if await get_user_by_email(payload.email):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    user_id = await create_user(payload.email, hash_password(payload.password))
    _set_session_cookie(request, response, user_id)
    row = await get_user_by_id(user_id)
    return UserPublic(**row)


@router.post("/login", response_model=UserPublic, dependencies=[Depends(_auth_rate_limit)])
async def login(payload: UserLogin, request: Request, response: Response):
    row = await get_user_by_email(payload.email)
    if not row or not verify_password(payload.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    _set_session_cookie(request, response, row["id"])
    return UserPublic(**row)


@router.post("/logout")
async def logout(request: Request, response: Response):
    response.delete_cookie(
        settings.COOKIE_NAME, httponly=True, secure=_cookie_secure(request), samesite="lax",
    )
    return {"message": "Logged out."}


@router.get("/me", response_model=UserPublic)
async def me(user: UUID = Depends(get_current_user)):
    row = await get_user_by_id(user)
    if not row:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return UserPublic(**row)
