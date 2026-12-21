"""Fail-closed authenticated clinician identity & RBAC dependency (Phase 6).

SECURITY PRINCIPLES:
- NEVER trust `clinician_name` from a request body as authentication.
- Tokens are loaded strictly from environment configuration (`CLINICIAN_AUTH_TOKENS`)
  using the format:
      token1:Dr. S. Patel, MD:attending,token2:Dr. A. Lee, MD:radiologist,token3:Dr. R. Kim, MD:resident
- Token comparison uses constant-time `hmac.compare_digest`.
- Fail-closed behavior:
  - If `CLINICIAN_AUTH_TOKENS` is not configured -> HTTP 503 (sensitive actions disabled).
  - If Authorization header is missing/invalid -> HTTP 401.
  - If authenticated role lacks permission -> HTTP 403.
- Tokens are NEVER logged or returned in API responses.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status

try:
    from backend.config import Settings, get_settings
except ImportError:
    from config import Settings, get_settings  # type: ignore[no-redef]

VALID_ROLES = {"attending", "radiologist", "resident", "viewer"}
APPROVAL_ROLES = {"attending", "radiologist"}


@dataclass(frozen=True)
class AuthenticatedClinician:
    """Verified clinician identity derived from Bearer auth token."""

    clinician_id: str
    display_name: str
    role: str  # attending | radiologist | resident | viewer


def parse_clinician_token_registry(raw: Optional[str]) -> List[Tuple[str, AuthenticatedClinician]]:
    """Parse `CLINICIAN_AUTH_TOKENS` env string into `(token, AuthenticatedClinician)` pairs.

    Supports either:
    - Semicolon-separated entries (safe for commas in titles like 'Dr. S. Patel, MD'):
      `tok1:Dr. S. Patel, MD:attending;tok2:Dr. R. Kim, MD:resident`
    - JSON array of objects:
      `[{"token": "tok1", "name": "Dr. S. Patel, MD", "role": "attending"}]`
    """
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    entries: List[Tuple[str, AuthenticatedClinician]] = []

    if text.startswith("["):
        import json
        try:
            items = json.loads(text)
            for idx, item in enumerate(items, start=1):
                if not isinstance(item, dict):
                    continue
                token = str(item.get("token", "")).strip()
                display_name = str(item.get("name", "")).strip()
                role = str(item.get("role", "")).strip().lower()
                if token and display_name and role in VALID_ROLES:
                    entries.append((
                        token,
                        AuthenticatedClinician(
                            clinician_id=f"CLN-{idx:03d}",
                            display_name=display_name,
                            role=role,
                        ),
                    ))
            return entries
        except Exception:
            return []

    for idx, item in enumerate(text.split(";"), start=1):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) < 3:
            continue
        token, display_name, role = parts[0], ":".join(parts[1:-1]).strip(), parts[-1].lower()
        if not token or not display_name or role not in VALID_ROLES:
            continue
        entries.append((
            token,
            AuthenticatedClinician(
                clinician_id=f"CLN-{idx:03d}",
                display_name=display_name,
                role=role,
            ),
        ))
    return entries


def _extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("Authorization", "")
    if not auth:
        return None
    parts = auth.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def get_authenticated_clinician(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> AuthenticatedClinician:
    """Authenticate Bearer token against environment-configured clinician registry."""
    raw_secret = settings.clinician_auth_tokens.get_secret_value() if settings.clinician_auth_tokens else ""
    registry = parse_clinician_token_registry(raw_secret)
    if not registry:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "CLINICIAN_AUTH_NOT_CONFIGURED",
                "message": (
                    "Sensitive clinician operations are disabled until CLINICIAN_AUTH_TOKENS "
                    "is configured in the server environment."
                ),
            },
        )

    token = _extract_bearer_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_code": "AUTHENTICATION_REQUIRED",
                "message": "Valid Authorization: Bearer <token> header is required.",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    matched: Optional[AuthenticatedClinician] = None
    for stored_token, clinician in registry:
        if hmac.compare_digest(token, stored_token):
            matched = clinician
    if matched is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_code": "INVALID_CREDENTIALS",
                "message": "Provided clinician authentication token is invalid.",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )
    return matched


def require_roles(allowed_roles: Iterable[str]):
    """Build a FastAPI dependency enforcing role-based authorization."""
    allowed_set = {r.lower() for r in allowed_roles}

    def _checker(
        clinician: AuthenticatedClinician = Depends(get_authenticated_clinician),
    ) -> AuthenticatedClinician:
        if clinician.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "INSUFFICIENT_ROLE",
                    "message": (
                        f"Role '{clinician.role}' is not authorized for this action. "
                        f"Required role: {sorted(allowed_set)}."
                    ),
                },
            )
        return clinician

    return _checker


require_approver_clinician = require_roles(APPROVAL_ROLES)
require_reviewer_clinician = require_roles({"attending", "radiologist", "resident"})
