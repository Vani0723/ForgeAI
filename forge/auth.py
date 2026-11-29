"""Authentication for the hosted UI.

* Passwords: salted PBKDF2-HMAC-SHA256 (260k iterations); only the hash is stored.
* Comparisons use hmac.compare_digest (constant time).
* Brute force: an account locks for 15 minutes after 5 failed attempts.
* Sign-up requires an invite code (FORGE_INVITE_CODE); with no code configured, sign-up is closed.
* An admin account can be bootstrapped from secrets (FORGE_ADMIN_USER / FORGE_ADMIN_PASSWORD), so a
  hosted app with an ephemeral disk always has a working login.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from .config import ROOT

DATA_DIR = Path(os.getenv("FORGE_DATA_DIR", ROOT / "data"))
USERS_FILE = DATA_DIR / "users.json"
ITERATIONS = 260_000
MAX_FAILS = 5
LOCK_SECONDS = 15 * 60
USERNAME_RE = re.compile(r"^[a-z0-9_]{3,24}$")
_lock = threading.Lock()


class AuthError(Exception):
    pass


def _hash(password: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return base64.b64encode(dk).decode()


def _load() -> dict:
    if USERS_FILE.exists():
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return {}


def _save(users: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, indent=2), encoding="utf-8")
    tmp.replace(USERS_FILE)


def validate_password(pw: str) -> None:
    if len(pw) < 10:
        raise AuthError("Password must be at least 10 characters")
    if not (re.search(r"[A-Za-z]", pw) and re.search(r"\d", pw)):
        raise AuthError("Password must contain letters and numbers")


def create_user(username: str, password: str, role: str = "user", overwrite: bool = False) -> None:
    username = username.strip().lower()
    if not USERNAME_RE.match(username):
        raise AuthError("Username: 3-24 characters, lowercase letters, digits or _")
    validate_password(password)
    with _lock:
        users = _load()
        if username in users and not overwrite:
            raise AuthError("Username already taken")
        salt = secrets.token_bytes(16)
        users[username] = {"salt": base64.b64encode(salt).decode(), "hash": _hash(password, salt), "role": role,
                           "created": int(time.time()), "fails": 0, "locked_until": 0}
        _save(users)


def delete_user(username: str) -> bool:
    with _lock:
        users = _load()
        if users.pop(username, None) is None:
            return False
        _save(users)
        return True


def list_users() -> list[dict]:
    return [{"username": u, "role": v["role"], "created": v["created"]} for u, v in _load().items()]


def authenticate(username: str, password: str) -> dict:
    """Return the user record or raise AuthError. Error messages never reveal whether a user exists."""
    username = (username or "").strip().lower()
    generic = AuthError("Invalid username or password")
    with _lock:
        users = _load()
        u = users.get(username)
        if u is None:
            _hash(password or "", b"0" * 16)  # same cost for unknown users (no timing oracle)
            raise generic
        now = time.time()
        if u.get("locked_until", 0) > now:
            mins = int((u["locked_until"] - now) // 60) + 1
            raise AuthError(f"Too many failed attempts. Try again in {mins} min.")
        ok = hmac.compare_digest(_hash(password or "", base64.b64decode(u["salt"])), u["hash"])
        if not ok:
            u["fails"] = u.get("fails", 0) + 1
            if u["fails"] >= MAX_FAILS:
                u["locked_until"] = now + LOCK_SECONDS
                u["fails"] = 0
            _save(users)
            raise generic
        u["fails"] = 0
        _save(users)
        return {"username": username, "role": u["role"]}


def signup(username: str, password: str, invite_code: str) -> dict:
    expected = os.getenv("FORGE_INVITE_CODE", "")
    if not expected:
        raise AuthError("Sign-up is closed on this deployment")
    if not hmac.compare_digest(invite_code.strip(), expected):
        raise AuthError("Invalid invite code")
    create_user(username, password)
    return {"username": username.strip().lower(), "role": "user"}


def bootstrap_admin() -> None:
    """Ensure the admin (and optional demo reviewer) accounts from secrets exist."""
    for user_env, pw_env, role in (("FORGE_ADMIN_USER", "FORGE_ADMIN_PASSWORD", "admin"),
                                   ("FORGE_DEMO_USER", "FORGE_DEMO_PASSWORD", "user")):
        user, pw = os.getenv(user_env, ""), os.getenv(pw_env, "")
        if user and pw and user.lower() not in _load():
            try:
                create_user(user, pw, role=role)
            except AuthError:
                pass
