"""Password hashing, JWT session cookies, and the register/login/logout/me routes
(real cookie handling through a real FastAPI app; the user "table" is an
in-memory dict, monkeypatched in — no database needed)."""
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.routes import auth
from config import settings
from core import ratelimit
from core.auth import (
    create_access_token,
    decode_access_token,
    get_current_user,
    hash_password,
    verify_password,
)

# -- password hashing ---------------------------------------------------------


def test_hash_roundtrips_and_rejects_wrong_password():
    h = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", h)
    assert not verify_password("wrong password", h)


def test_same_password_hashes_differently_each_time():
    # bcrypt salts per call -- two hashes of the same password must differ,
    # otherwise a leaked hash table would reveal which users share a password.
    assert hash_password("same") != hash_password("same")


# -- JWT ------------------------------------------------------------------


def test_token_roundtrips_to_the_same_user_id():
    uid = uuid4()
    token = create_access_token(uid)
    assert decode_access_token(token) == uid


def test_tampered_token_is_rejected():
    token = create_access_token(uuid4())
    assert decode_access_token(token + "x") is None


def test_expired_token_is_rejected():
    expired = jwt.encode(
        {"sub": str(uuid4()), "exp": datetime.now(timezone.utc) - timedelta(days=1)},
        settings.SECRET_KEY,
        algorithm="HS256",
    )
    assert decode_access_token(expired) is None


def test_create_token_fails_loudly_without_a_secret_key(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_access_token(uuid4())


# -- get_current_user dependency -------------------------------------------


def _app_with_protected_route():
    app = FastAPI()

    @app.get("/whoami")
    async def whoami(user: UUID = Depends(get_current_user)):
        return {"user_id": str(user)}

    return TestClient(app)


def test_protected_route_rejects_missing_cookie():
    c = _app_with_protected_route()
    r = c.get("/whoami")
    assert r.status_code == 401


def test_protected_route_rejects_bad_cookie():
    c = _app_with_protected_route()
    c.cookies.set(settings.COOKIE_NAME, "not-a-real-token")
    r = c.get("/whoami")
    assert r.status_code == 401


def test_protected_route_accepts_a_valid_cookie():
    c = _app_with_protected_route()
    uid = uuid4()
    c.cookies.set(settings.COOKIE_NAME, create_access_token(uid))
    r = c.get("/whoami")
    assert r.status_code == 200 and r.json()["user_id"] == str(uid)


# -- register / login / logout / me routes, with a fake user table --------


@pytest.fixture
def client(monkeypatch):
    # Every test here registers/logs in from the same TestClient IP; reset the
    # per-IP auth rate limit so tests don't 429 depending on run order.
    ratelimit.clear()
    users_by_email: dict[str, dict] = {}
    users_by_id: dict[UUID, dict] = {}

    async def fake_create_user(email: str, password_hash: str) -> UUID:
        if email in users_by_email:
            raise AssertionError("duplicate check should happen before create_user is called")
        uid = uuid4()
        row = {"id": uid, "email": email, "password_hash": password_hash,
               "created_at": datetime.now(timezone.utc)}
        users_by_email[email] = row
        users_by_id[uid] = row
        return uid

    async def fake_get_user_by_email(email: str):
        return users_by_email.get(email)

    async def fake_get_user_by_id(user_id: UUID):
        return users_by_id.get(user_id)

    monkeypatch.setattr(auth, "create_user", fake_create_user)
    monkeypatch.setattr(auth, "get_user_by_email", fake_get_user_by_email)
    monkeypatch.setattr(auth, "get_user_by_id", fake_get_user_by_id)

    app = FastAPI()
    app.include_router(auth.router)
    return TestClient(app)


def test_register_sets_a_cookie_and_returns_the_user(client):
    r = client.post("/api/auth/register", json={"email": "a@example.com", "password": "hunter22222"})
    assert r.status_code == 201
    assert r.json()["email"] == "a@example.com"
    assert settings.COOKIE_NAME in r.cookies


def test_register_rejects_a_duplicate_email(client):
    client.post("/api/auth/register", json={"email": "dupe@example.com", "password": "hunter22222"})
    r = client.post("/api/auth/register", json={"email": "dupe@example.com", "password": "different11"})
    assert r.status_code == 409


def test_register_rejects_a_short_password(client):
    r = client.post("/api/auth/register", json={"email": "short@example.com", "password": "short"})
    assert r.status_code == 422


def test_login_with_right_and_wrong_password(client):
    client.post("/api/auth/register", json={"email": "b@example.com", "password": "hunter22222"})
    ok = client.post("/api/auth/login", json={"email": "b@example.com", "password": "hunter22222"})
    assert ok.status_code == 200 and settings.COOKIE_NAME in ok.cookies

    bad = client.post("/api/auth/login", json={"email": "b@example.com", "password": "wrong"})
    assert bad.status_code == 401


def test_login_with_unknown_email(client):
    r = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "whatever1"})
    assert r.status_code == 401


def test_me_reflects_the_logged_in_user_then_logout_revokes_it(client):
    client.post("/api/auth/register", json={"email": "c@example.com", "password": "hunter22222"})
    me = client.get("/api/auth/me")
    assert me.status_code == 200 and me.json()["email"] == "c@example.com"

    client.post("/api/auth/logout")
    after = client.get("/api/auth/me")
    assert after.status_code == 401


# -- Secure cookie behind the production proxies --------------------------------


def _register_cookie_header(client: TestClient, email: str, **kw) -> str:
    r = client.post("/api/auth/register", json={"email": email, "password": "hunter22222"}, **kw)
    assert r.status_code == 201
    return r.headers["set-cookie"].lower()


def test_cookie_is_not_secure_over_plain_http(client, monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    assert "secure" not in _register_cookie_header(client, "http@example.com")


def test_cookie_is_secure_when_the_request_arrived_over_https(client, monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    https = TestClient(client.app, base_url="https://testserver")
    assert "secure" in _register_cookie_header(https, "https@example.com")


def test_trusted_proxy_forwarded_proto_makes_the_cookie_secure(client, monkeypatch):
    # The prod stack: Caddy terminates TLS and nginx forwards plain HTTP with
    # X-Forwarded-Proto: https; uvicorn's --proxy-headers rewrites the scheme
    # only when the connecting peer is a trusted proxy.
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    trusted = TestClient(ProxyHeadersMiddleware(client.app, trusted_hosts="testclient"))
    untrusted = TestClient(ProxyHeadersMiddleware(client.app, trusted_hosts="10.0.0.1"))
    hdr = {"X-Forwarded-Proto": "https"}
    assert "secure" in _register_cookie_header(trusted, "proxied@example.com", headers=hdr)
    assert "secure" not in _register_cookie_header(untrusted, "spoofed@example.com", headers=hdr)


# -- signup modes -----------------------------------------------------------------


def _try_register(client, email, invite_code=None):
    body = {"email": email, "password": "hunter22222"}
    if invite_code is not None:
        body["invite_code"] = invite_code
    return client.post("/api/auth/register", json=body)


def test_open_signup_needs_no_code(client, monkeypatch):
    monkeypatch.setattr(settings, "SIGNUP_MODE", "open")
    assert client.get("/api/auth/signup").json() == {"mode": "open"}
    assert _try_register(client, "open@example.com").status_code == 201


def test_invite_signup_requires_the_right_code(client, monkeypatch):
    monkeypatch.setattr(settings, "SIGNUP_MODE", "invite")
    monkeypatch.setattr(settings, "SIGNUP_INVITE_CODE", "letmein-123")
    assert client.get("/api/auth/signup").json() == {"mode": "invite"}
    assert _try_register(client, "none@example.com").status_code == 403
    assert _try_register(client, "wrong@example.com", "nope").status_code == 403
    assert _try_register(client, "right@example.com", "letmein-123").status_code == 201


def test_invite_mode_without_a_code_configured_fails_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "SIGNUP_MODE", "invite")
    monkeypatch.setattr(settings, "SIGNUP_INVITE_CODE", "")
    assert client.get("/api/auth/signup").json() == {"mode": "closed"}
    assert _try_register(client, "x@example.com", "").status_code == 403


def test_closed_signup_still_allows_existing_users_to_log_in(client, monkeypatch):
    monkeypatch.setattr(settings, "SIGNUP_MODE", "open")
    _try_register(client, "early@example.com")
    monkeypatch.setattr(settings, "SIGNUP_MODE", "closed")
    assert _try_register(client, "late@example.com").status_code == 403
    r = client.post("/api/auth/login", json={"email": "early@example.com", "password": "hunter22222"})
    assert r.status_code == 200
