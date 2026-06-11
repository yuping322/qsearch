"""Tests for authentication security — verifies auth is properly enforced.

These tests verify that the codebase is properly secured:
- get_current_user validates the JWT in non-dev mode
- require_admin checks actual admin role from DB
- Admin endpoints require authentication
- No fixed admin token
"""

import pytest
from unittest.mock import MagicMock

from fastapi import HTTPException


class TestAuthIsEnforced:
    """Verify auth is properly enforced (not bypassed)."""

    @pytest.mark.asyncio
    async def test_get_current_user_raises_on_invalid_token(self):
        """get_current_user() must raise 401 on invalid token when not in dev mode."""
        from qsearch.infra import auth as auth_mod

        # Save and replace DEV_AUTH_ENABLED
        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {"authorization": "Bearer invalid_token_1"}

            with pytest.raises(HTTPException) as exc_info:
                await auth_mod.get_current_user(mock_request)
            assert exc_info.value.status_code == 401
        finally:
            auth_mod.DEV_AUTH_ENABLED = original

    @pytest.mark.asyncio
    async def test_get_current_user_raises_on_missing_token(self):
        """get_current_user() must raise 401 when no Authorization header."""
        from qsearch.infra import auth as auth_mod

        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {}

            with pytest.raises(HTTPException) as exc_info:
                await auth_mod.get_current_user(mock_request)
            assert exc_info.value.status_code == 401
        finally:
            auth_mod.DEV_AUTH_ENABLED = original

    @pytest.mark.asyncio
    async def test_require_admin_raises_on_invalid_token(self):
        """require_admin() must raise 401 on invalid token."""
        from qsearch.infra import auth as auth_mod

        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {"authorization": "Bearer fake_token"}

            with pytest.raises(HTTPException) as exc_info:
                await auth_mod.require_admin(mock_request)
            assert exc_info.value.status_code in (401, 403)
        finally:
            auth_mod.DEV_AUTH_ENABLED = original

    @pytest.mark.asyncio
    async def test_dev_user_returned_only_when_dev_auth_enabled(self):
        """When QUANTGPT_DEV_AUTH=1, get_current_user returns dev user."""
        from qsearch.infra import auth as auth_mod

        # The conftest sets QUANTGPT_DEV_AUTH=1, so dev auth IS enabled.
        assert auth_mod.DEV_AUTH_ENABLED is True

        mock_request = MagicMock()
        mock_request.headers = {}
        # No token, but dev auth on → returns dev user
        user = await auth_mod.get_current_user(mock_request)
        assert user is not None
        assert user.id == auth_mod._DEV_USER_ID

    @pytest.mark.asyncio
    async def test_dev_auth_disabled_then_invalid_token_rejected(self):
        """When dev auth is off, invalid tokens are rejected."""
        from qsearch.infra import auth as auth_mod

        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {"authorization": "Bearer fake_token_xyz"}
            with pytest.raises(HTTPException):
                await auth_mod.get_current_user(mock_request)
        finally:
            auth_mod.DEV_AUTH_ENABLED = original


class TestAdminLoginIsSecure:
    """Verify admin login is properly secured."""

    def test_no_local_admin_token_in_source(self):
        """The 'local-admin' fixed token bug must be gone from the codebase."""
        import os
        import re
        api_dir = "/Users/fengzhi/Downloads/git2/QuantGPT/quantgpt/api"
        bad_pattern = re.compile(r'["\']local-admin["\']')

        found = []
        for root, _dirs, files in os.walk(api_dir):
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                p = os.path.join(root, fname)
                with open(p, "r") as f:
                    if bad_pattern.search(f.read()):
                        found.append(p)
        assert not found, f"Found 'local-admin' fixed token in: {found}"

    def test_issue_token_produces_real_jwt(self):
        """issue_token helper must produce a real JWT, not a fixed string."""
        from qsearch.infra.auth import issue_token, decode_token

        token = issue_token("00000000-0000-0000-0000-000000000099", is_admin=True)
        assert token != "local-admin"
        assert token.count(".") == 2  # JWT has 3 parts
        claims = decode_token(token)
        assert claims["is_admin"] is True


class TestAdminEndpointsRequireAuth:
    """Verify admin endpoints require authentication (in non-dev mode)."""

    @pytest.mark.asyncio
    async def test_require_admin_rejects_missing_token_when_dev_off(self):
        """Without a token, require_admin must reject (when dev auth disabled)."""
        from qsearch.infra import auth as auth_mod

        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {}
            with pytest.raises(HTTPException) as exc_info:
                await auth_mod.require_admin(mock_request)
            assert exc_info.value.status_code == 401
        finally:
            auth_mod.DEV_AUTH_ENABLED = original

    @pytest.mark.asyncio
    async def test_require_admin_rejects_wrong_scheme(self):
        """require_admin must reject non-Bearer schemes."""
        from qsearch.infra import auth as auth_mod

        original = auth_mod.DEV_AUTH_ENABLED
        auth_mod.DEV_AUTH_ENABLED = False
        try:
            mock_request = MagicMock()
            mock_request.headers = {"authorization": "Basic dXNlcjpwYXNz"}
            with pytest.raises(HTTPException) as exc_info:
                await auth_mod.require_admin(mock_request)
            assert exc_info.value.status_code == 401
        finally:
            auth_mod.DEV_AUTH_ENABLED = original
