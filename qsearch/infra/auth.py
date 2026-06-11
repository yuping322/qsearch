"""Authentication for QuantGPT.

Real JWT-based authentication. A fixed dev user is only returned when
``QUANTGPT_DEV_AUTH=1`` is set in the environment (so local dev keeps working
without a login flow). In any other mode, requests must carry a valid bearer
token signed with ``QUANTGPT_JWT_SECRET`` (or a generated per-process secret
if none is configured). Decode failures raise 401.
"""

import logging
import os
import time
import uuid as _uuid_mod

import jwt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from qsearch.infra.db import get_db
from qsearch.infra.models import User

logger = logging.getLogger(__name__)

_DEV_USER_ID = _uuid_mod.UUID("00000000-0000-0000-0000-000000000099")
GUEST_USER_ID = "00000000-0000-0000-0000-000000000001"

# In dev mode (QUANTGPT_DEV_AUTH=1) all requests authenticate as the dev user.
# This is the only way to short-circuit auth, and it must be set explicitly.
DEV_AUTH_ENABLED = os.environ.get("QUANTGPT_DEV_AUTH", "0") == "1"

# BUG-AUDIT (2026-06-10): refuse to honour ``QUANTGPT_DEV_AUTH=1`` in a
# production environment. The previous implementation happily enabled
# the dev-mode bypass for any caller whenever the env var was set, even
# if ``QUANTGPT_ENV=production`` was configured — a single mis-set
# variable gave every anonymous caller admin access via
# ``require_admin``. Detect this at import time and refuse to start.
_ENV = os.environ.get("QUANTGPT_ENV", "development").strip().lower()
_IS_PRODUCTION = _ENV in ("production", "prod", "live")
if DEV_AUTH_ENABLED and _IS_PRODUCTION:
    raise RuntimeError(
        "QUANTGPT_DEV_AUTH=1 is forbidden when QUANTGPT_ENV is "
        f"{_ENV!r}. The dev-mode bypass grants every request admin "
        "access without any token validation, and cannot be enabled "
        "in production. Remove the env var or change QUANTGPT_ENV."
    )

# JWT secret. If not set, fall back to a per-process random secret. This means
# tokens issued in one process are not valid in another, which is the safe
# default for a security-sensitive setting.
#
# BUG-AUDIT (2026-06-10): in production we REFUSE the random-secret
# fallback because it silently breaks multi-process / multi-worker
# deployments — a token issued by worker A is rejected by worker B
# because they have different secrets. Operators tend to interpret
# the resulting 401s as a JWT bug rather than a config bug, which
# leads to weakened secrets being set in production to "fix" it.
# In production we fail-fast so the operator sees the real problem.
_JWT_SECRET = os.environ.get("QUANTGPT_JWT_SECRET") or os.environ.get("JWT_SECRET_KEY")
if not _JWT_SECRET:
    if _IS_PRODUCTION:
        raise RuntimeError(
            "QUANTGPT_JWT_SECRET is required when QUANTGPT_ENV is "
            f"{_ENV!r}. The per-process random fallback would break "
            "multi-worker deployments. Set a strong shared secret in "
            "your environment or secrets manager."
        )
    _JWT_SECRET = os.urandom(32).hex()
_JWT_ALG = "HS256"


def _get_dev_user() -> User:
    return User(id=_DEV_USER_ID, email="dev@localhost", nickname="Local User")


def _decode_bearer(request: Request) -> dict:
    """Extract and validate a JWT from the Authorization header.

    Raises 401 on missing / malformed / expired / wrong-signature tokens.
    """
    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = auth.split(" ", 1)[1].strip()
    try:
        claims = jwt.decode(token, _JWT_SECRET, algorithms=[_JWT_ALG])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired")
    except jwt.InvalidTokenError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Invalid token: {e}")
    return claims


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    if DEV_AUTH_ENABLED:
        return _get_dev_user()
    claims = _decode_bearer(request)
    sub = claims.get("sub")
    if not sub:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token missing sub claim")
    try:
        user_uuid = _uuid_mod.UUID(str(sub))
    except (ValueError, TypeError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token sub is not a valid UUID")
    res = await db.execute(select(User).where(User.id == user_uuid))
    user = res.scalar_one_or_none()
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found")
    return user


async def get_optional_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User | None:
    if DEV_AUTH_ENABLED:
        return _get_dev_user()
    auth = request.headers.get("Authorization", "")
    if not auth:
        return None
    return await get_current_user(request, db)


async def require_admin(request: Request, db: AsyncSession = Depends(get_db)) -> bool:
    if DEV_AUTH_ENABLED:
        # BUG-AUDIT: log a one-line warning so operators inspecting logs
        # can detect that admin actions are NOT being authorised against
        # the database (dev-mode bypass). The bypass is the intended
        # design — DEV_AUTH_ENABLED only flips on for local dev — but
        # it must be visible in logs so a misconfigured production
        # deployment is easy to spot.
        logger.warning(
            "[auth] require_admin: DEV_AUTH_ENABLED=1, bypassing DB "
            "admin check. This must NEVER happen in production."
        )
        return True
    claims = _decode_bearer(request)
    sub = claims.get("sub")
    if not sub:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token missing sub claim")
    try:
        user_uuid = _uuid_mod.UUID(str(sub))
    except (ValueError, TypeError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token sub is not a valid UUID")
    # Verify the user exists, is active, and has admin privileges in DB.
    # JWT claims alone are not sufficient — a revoked admin user must be
    # rejected even if their token has not yet expired.
    res = await db.execute(select(User).where(User.id == user_uuid))
    user = res.scalar_one_or_none()
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found")
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "User is deactivated")
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin privileges required")
    return True


def decode_token(token: str) -> dict:
    """Decode a JWT and return its claims.

    In dev mode (QUANTGPT_DEV_AUTH=1) this is a stub: it returns a
    pre-baked dev-user claims dict regardless of the input token, so
    local development flows can short-circuit real JWT validation.

    Outside dev mode, this calls ``jwt.decode`` and raises
    ``jwt.InvalidTokenError`` on failure.
    """
    if DEV_AUTH_ENABLED:
        # BUG-AUDIT (2026-06-08, BUG-DEVTOKEN-SILENT-ADMIN): the previous
        # implementation returned a hard-coded ``{"is_admin": True, ...}``
        # claims dict with NO log line, so any consumer that called
        # ``decode_token`` to check admin status (e.g. WebSocket auth, an
        # admin-only REST route) silently got admin access in dev mode
        # without a single audit line. ``require_admin`` (line 110) emits
        # a warning in the same scenario — mirror it here so the
        # dev-mode admin grant is visible in the log when this entry
        # point is used.
        logger.warning(
            "[auth] decode_token: DEV_AUTH_ENABLED=1, returning dev "
            "claims (is_admin=True) without token validation. This "
            "must NEVER happen in production."
        )
        return {
            "sub": str(_DEV_USER_ID),
            "is_admin": True,
            "type": "access",
        }
    # BUG-AUDIT (2026-06-06, BUG-DEVTOKEN-EMPTY): guard against
    # ``None`` / empty / non-string tokens in production. The previous
    # implementation passed any input straight to ``jwt.decode`` which
    # raises ``jwt.DecodeError`` (subclass of ``InvalidTokenError``)
    # — but that bubbles up as a generic 500 instead of a 401 in
    # middleware that doesn't translate the exception. Reject the
    # obviously-bad inputs up-front so callers get the correct
    # ``InvalidTokenError`` with a useful message.
    if not token or not isinstance(token, str):
        import jwt as _jwt
        raise _jwt.InvalidTokenError(
            f"Token must be a non-empty string, got {type(token).__name__}"
        )
    return jwt.decode(token, _JWT_SECRET, algorithms=[_JWT_ALG])


def issue_token(user_id: str, is_admin: bool = False, ttl_seconds: int = 86400) -> str:
    """Issue a signed JWT for the given user. Helper for tests and login flows."""
    now = int(time.time())
    payload = {
        "sub": str(user_id),
        "is_admin": is_admin,
        "iat": now,
        "exp": now + ttl_seconds,
        "type": "access",
    }
    return jwt.encode(payload, _JWT_SECRET, algorithm=_JWT_ALG)
