"""API authentication and role-based authorization.

Two backends:

``none``
    Every caller is trusted with every action. Development and tests only.

``api_key``
    Shared-secret keys supplied via ``ASSAY_SECURITY__API_KEYS`` (never in YAML,
    never in git), each carrying a role. Compared with
    :func:`secrets.compare_digest` over bytes, so timing does not leak and a
    non-ASCII key is refused rather than crashing the comparison.

Roles, least to most privileged:

``viewer``
    Reads. Anonymous callers are viewers when ``anonymous_read`` is on, which is
    what lets the console and a public demo be browsed without a key.
``engineer``
    Every write except a governance decision: uploads, training, deployment,
    prediction, feedback, rollback.
``approver``
    Everything, including approving, rejecting and moving a version between
    stages -- the decisions that put a model in front of users.

A production deployment would put OIDC or a gateway authorizer behind the same
:class:`Principal`; nothing outside this module depends on how a caller was
identified.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import Request

from assay.core.config import ApiKey, Settings, get_settings
from assay.core.exceptions import AuthenticationError, AuthorizationError
from assay.core.logging import get_logger

logger = get_logger(__name__)

ROLES = ("viewer", "engineer", "approver")
_RANK = {role: rank for rank, role in enumerate(ROLES)}

# Reachable without credentials whatever the configuration: liveness, readiness,
# the Prometheus scrape (protected at the network layer), the API docs, and the
# console shell -- which itself calls the API and is subject to these rules.
PUBLIC_PATHS = frozenset(
    {
        "/",
        "/health",
        "/health/live",
        "/health/ready",
        "/metrics",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/dashboard",
        "/favicon.ico",
    }
)

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Governance decisions need an approver; every other write needs an engineer.
# Registering a policy is one: it sets the bar every later decision is held
# to. Matched at the end of the path, so neither a leftover prefix nor a
# trailing slash can make an approval look like an ordinary write.
APPROVER_PATHS = (
    re.compile(r"/api/v1/models/[^/]+/versions/[^/]+/(approve|reject|stage)/?$"),
    re.compile(r"/api/v1/hallmarks/[^/]+/(approve|reject|revoke)/?$"),
    re.compile(r"/api/v1/policies/?$"),
    re.compile(r"/api/v1/artifacts/policy/?$"),
    # Importing despite the hub's licence policy is a governance decision.
    re.compile(r"/api/v1/hub/licence-exceptions/?$"),
)


@dataclass(frozen=True)
class Principal:
    """Who is making the request, and what they may do."""

    subject: str
    authenticated: bool = False
    role: str = "viewer"

    @property
    def is_anonymous(self) -> bool:
        return not self.authenticated

    def can(self, role: str) -> bool:
        return _RANK[self.role] >= _RANK[role]


ANONYMOUS = Principal(subject="anonymous", authenticated=False, role="viewer")

# With authentication switched off every caller is trusted with every action.
_UNAUTHENTICATED_TRUSTED = Principal(subject="anonymous", authenticated=False, role="approver")


class AuthBackend(Protocol):
    name: str

    def authenticate(self, request: Request) -> Principal: ...


class NoAuthBackend:
    """Authentication is disabled: every caller may do everything."""

    name = "none"
    header = "X-API-Key"

    def authenticate(self, request: Request) -> Principal:
        return _UNAUTHENTICATED_TRUSTED


class ApiKeyBackend:
    """Shared-secret keys presented in a header, each with a role."""

    name = "api_key"

    def __init__(self, keys: list[ApiKey], header: str = "X-API-Key") -> None:
        self.header = header
        self._keys = [k for k in keys if k.key.get_secret_value()]
        if not self._keys:
            logger.error(
                "auth.no_api_keys_configured",
                extra={
                    "impact": "every write will be refused",
                    "fix": "set ASSAY_SECURITY__API_KEYS to a JSON list of keys",
                },
            )

    def authenticate(self, request: Request) -> Principal:
        """The key's principal, the anonymous viewer when no key is presented,
        or an error for a key that matches nothing."""
        presented = request.headers.get(self.header)
        if not presented:
            return ANONYMOUS
        offered = presented.encode("utf-8")
        for known in self._keys:
            if secrets.compare_digest(offered, known.key.get_secret_value().encode("utf-8")):
                return Principal(
                    subject=known.name or f"key:{_key_tag(known)}",
                    authenticated=True,
                    role=known.role,
                )
        raise AuthenticationError("invalid API key", header=self.header)


def _key_tag(key: ApiKey) -> str:
    """A short, non-reversible tag for an unnamed key, for the audit log."""
    from assay.core.utils import hash_text

    return hash_text(key.key.get_secret_value())[:8]


def build_auth_backend(settings: Settings | None = None) -> NoAuthBackend | ApiKeyBackend:
    settings = settings or get_settings()
    security = settings.security
    if security.auth_backend == "api_key":
        return ApiKeyBackend(security.api_keys, security.api_key_header)
    if settings.is_production:
        logger.error(
            "auth.disabled_in_production",
            extra={
                "auth_backend": "none",
                "impact": "the API accepts unauthenticated writes",
                "fix": "set security.auth_backend to api_key and supply keys",
            },
        )
    return NoAuthBackend()


def route_path(scope: Mapping[str, Any]) -> str:
    """The path the router matches: the request path without its mount prefix.

    ``uvicorn --root-path /x`` puts the prefix in both ``root_path`` and
    ``path``, and the router strips it before matching. Authorization strips it
    the same way, so it judges the route that will actually run.
    """
    path: str = scope["path"]
    root: str = scope.get("root_path", "")
    if root and path.startswith(root) and (len(path) == len(root) or path[len(root)] == "/"):
        return path[len(root) :] or "/"
    return path


def required_role(method: str, path: str) -> str | None:
    """The least role a request needs, or None when the path is public."""
    if path in PUBLIC_PATHS or path.startswith("/static"):
        return None
    if method.upper() in READ_METHODS:
        return "viewer"
    if any(pattern.search(path) for pattern in APPROVER_PATHS):
        return "approver"
    return "engineer"


def request_actor(request: Request) -> str:
    """Who is making this request, as the audit log should record it.

    Always the authenticated principal -- never a value the caller supplies in
    the body, which anyone could set to anyone.
    """
    principal = getattr(request.state, "principal", None)
    return principal.subject if principal is not None else ANONYMOUS.subject


class AuthMiddlewareState:
    """Holds the backend and decides what each request may do."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.backend = build_auth_backend(self.settings)

    def authenticate(self, request: Request) -> Principal:
        """The caller's principal, or an error the middleware turns into 401/403."""
        principal = self.backend.authenticate(request)
        needed = required_role(request.method, route_path(request.scope))
        if needed is None or self.backend.name == "none":
            return principal
        if principal.is_anonymous:
            if needed == "viewer" and self.settings.security.anonymous_read:
                return principal
            raise AuthenticationError(
                f"this action needs an API key in the {self.backend.header} header",
                header=self.backend.header,
            )
        if not principal.can(needed):
            raise AuthorizationError(
                f"this action needs the {needed} role; the key presented has the "
                f"{principal.role} role",
                required_role=needed,
                role=principal.role,
            )
        return principal
