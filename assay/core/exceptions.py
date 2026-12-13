"""Platform exception hierarchy.

Every failure mode the platform can hit has a named exception carrying a stable
machine-readable ``code`` and a ``details`` payload.  The API layer maps these
onto HTTP status codes (see :mod:`assay.api.errors`) and the pipeline layer maps
them onto pipeline stage failures.  Nothing in the platform is allowed to
swallow one of these silently -- see ``docs/troubleshooting.md``.
"""

from __future__ import annotations

from typing import Any


class AssayError(Exception):
    """Base class for every error raised deliberately by the platform."""

    code: str = "assay_error"
    http_status: int = 500
    # HTTP headers the API sends with the error, such as Retry-After on a 429.
    headers: dict[str, str] | None = None

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.details:
            return f"{self.message} ({self.details})"
        return self.message


# --------------------------------------------------------------------------- #
# Configuration / environment
# --------------------------------------------------------------------------- #
class ConfigurationError(AssayError):
    code = "configuration_error"
    http_status = 500


class ProviderUnavailableError(AssayError):
    """A backing provider (AWS, LLM vendor, MLflow server) is not reachable."""

    code = "provider_unavailable"
    http_status = 503


class DependencyMissingError(AssayError):
    """An optional dependency is required for the requested backend."""

    code = "dependency_missing"
    http_status = 501


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class DataError(AssayError):
    code = "data_error"
    http_status = 400


class DataValidationError(DataError):
    """Raised when a dataset fails a blocking expectation suite."""

    code = "data_validation_failed"
    http_status = 422


class DatasetNotFoundError(DataError):
    code = "dataset_not_found"
    http_status = 404


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
class TrainingError(AssayError):
    code = "training_failed"


class EvaluationError(AssayError):
    code = "evaluation_failed"


class TuningError(AssayError):
    code = "tuning_failed"


# --------------------------------------------------------------------------- #
# Registry / approval
# --------------------------------------------------------------------------- #
class RegistryError(AssayError):
    code = "registry_error"


class ModelNotFoundError(RegistryError):
    code = "model_not_found"
    http_status = 404


class InvalidStageTransitionError(RegistryError):
    code = "invalid_stage_transition"
    http_status = 409


# --------------------------------------------------------------------------- #
# Artifacts (models, prompts, golden sets, policies, ...)
# --------------------------------------------------------------------------- #
class ArtifactError(AssayError):
    """The artifact cannot be recorded as given (bad name, kind or content)."""

    code = "artifact_invalid"
    http_status = 422


class ArtifactNotFoundError(ArtifactError):
    code = "artifact_not_found"
    http_status = 404


class ArtifactConflictError(ArtifactError):
    """A recorded version already holds different content.

    Records are immutable: the same kind, name and version can never come to
    mean other content, which is what lets a decision bind to it.
    """

    code = "artifact_conflict"
    http_status = 409


class ModelFileMismatchError(ArtifactConflictError):
    """A model file does not hash to the SHA-256 in its artifact record (B15).

    It is refused before it is deserialised: a file swapped behind a hallmark
    never runs.
    """

    code = "artifact_file_mismatch"
    http_status = 409


class PromptSpecError(ArtifactError):
    """A prompt version is malformed: its template, schemas or parameters."""

    code = "prompt_invalid"


class PromptRenderError(ArtifactError):
    """A prompt version could not be rendered with the variables given."""

    code = "prompt_render_failed"


class PromptOutputError(ArtifactError):
    """A model's output does not satisfy the prompt version's output schema."""

    code = "prompt_output_invalid"


class GoldenSetError(ArtifactError):
    """A golden set is malformed: its items, splits, schema, provenance or licence."""

    code = "golden_set_invalid"


class PolicyError(ArtifactError):
    """A policy is malformed: an unknown field, or a value out of range."""

    code = "policy_invalid"


class ApprovalRejectedError(AssayError):
    """The candidate model did not clear the configured approval gate."""

    code = "approval_rejected"
    http_status = 409


# --------------------------------------------------------------------------- #
# Hallmarks and routes (Phase 2, docs/hallmarks.md)
# --------------------------------------------------------------------------- #
class HallmarkError(AssayError):
    """A hallmark or route operation cannot proceed as asked."""

    code = "hallmark_error"
    http_status = 409


class HallmarkNotFoundError(HallmarkError):
    code = "hallmark_not_found"
    http_status = 404


class HallmarkStateError(HallmarkError):
    """The hallmark's status does not allow this move (only pending and valid move)."""

    code = "hallmark_state"
    http_status = 409


class HallmarkRefusedError(HallmarkError):
    """The checks did not pass; the details name every failed check."""

    code = "hallmark_refused"
    http_status = 409


class EvidenceMissingError(HallmarkError):
    """The policy requires evidence the request did not name."""

    code = "evidence_missing"
    http_status = 422


class NoValidHallmarkError(HallmarkError):
    """Nothing valid covers this request: no hallmark, no traffic (I1)."""

    code = "no_valid_hallmark"
    http_status = 409


class HallmarkStaleError(HallmarkError):
    """Something the hallmark names changed since it was issued, and the policy refuses."""

    code = "hallmark_stale"
    http_status = 409


class RouteNotFoundError(HallmarkError):
    code = "route_not_found"
    http_status = 404


class RouteConflictError(HallmarkError):
    """The route changed after it was read; read it again and retry."""

    code = "route_conflict"
    http_status = 409


class PromotionRefusedError(HallmarkError):
    """A route cannot move to this hallmark: it does not serve, or the route is not ready."""

    code = "promotion_refused"
    http_status = 409


class CanaryRunningError(HallmarkError):
    """A canary run is already moving the route: one run moves a route at a time."""

    code = "canary_running"
    http_status = 409


class CanaryNotFoundError(HallmarkError):
    """No such canary run, or none running on the route."""

    code = "canary_not_found"
    http_status = 404


class AliasDirectMoveError(HallmarkError):
    """Stages and routes move only through promote and rollback."""

    code = "alias_direct_move"
    http_status = 409


class ApproverIsAuthorError(HallmarkError):
    """Separation of duties (I5): the approver may not be the artifact's author."""

    code = "approver_is_author"
    http_status = 403


class ApproverUnidentifiedError(HallmarkError):
    """Separation of duties (I5) needs identities; with authentication off there are none."""

    code = "approver_unidentified"
    http_status = 403


class UsageWindowError(AssayError):
    """A usage window that is not a count of minutes, hours or days."""

    code = "invalid_window"
    http_status = 422


class SigningError(AssayError):
    """The hallmark signing key is missing, unreadable or not an Ed25519 key."""

    code = "signing_key_error"
    http_status = 500


# --------------------------------------------------------------------------- #
# The governed gateway (Phase 3, docs/gateway.md)
# --------------------------------------------------------------------------- #
class BudgetExceededError(AssayError):
    """The route has spent its budget for the period; calls resume when the
    period ends, which ``Retry-After`` gives in seconds."""

    code = "budget_exceeded"
    http_status = 429

    def __init__(self, message: str, *, retry_after_seconds: int, **details: Any) -> None:
        super().__init__(message, retry_after_seconds=retry_after_seconds, **details)
        self.headers = {"Retry-After": str(retry_after_seconds)}


class GuardrailBlockedError(AssayError):
    """A guardrail of the policy in force blocked the call. It names the pattern
    and the side it was found on, never the text it matched."""

    code = "guardrail_blocked"
    http_status = 422


# --------------------------------------------------------------------------- #
# Deployment / serving
# --------------------------------------------------------------------------- #
class DeploymentError(AssayError):
    code = "deployment_failed"


class DeploymentNotFoundError(DeploymentError):
    code = "deployment_not_found"
    http_status = 404


class EndpointUnhealthyError(DeploymentError):
    code = "endpoint_unhealthy"
    http_status = 503


class RollbackError(DeploymentError):
    code = "rollback_failed"


class ModelNotLoadedError(AssayError):
    """Inference was requested but no model is currently serving."""

    code = "model_not_loaded"
    http_status = 503


class PredictionError(AssayError):
    code = "prediction_failed"
    http_status = 400


# --------------------------------------------------------------------------- #
# Monitoring / drift / retraining
# --------------------------------------------------------------------------- #
class InvalidPredictionInputError(PredictionError):
    """The request does not match the serving version's input contract."""

    code = "invalid_prediction_input"
    http_status = 422


class PredictionNotFoundError(PredictionError):
    """Feedback for a request the platform never served."""

    code = "prediction_not_found"
    http_status = 404


class MonitoringError(AssayError):
    code = "monitoring_error"


class DriftError(AssayError):
    code = "drift_error"


class InsufficientDataError(AssayError):
    """Not enough observations to compute a statistic honestly."""

    code = "insufficient_data"
    http_status = 409


class RetrainingError(AssayError):
    code = "retraining_failed"


# --------------------------------------------------------------------------- #
# LLMOps
# --------------------------------------------------------------------------- #
class LLMError(AssayError):
    code = "llm_error"


class LLMProviderError(LLMError):
    code = "llm_provider_error"
    http_status = 502


class LLMRateLimitError(LLMProviderError):
    code = "llm_rate_limited"
    http_status = 429


class UpstreamError(LLMProviderError):
    """A prompt route's configured endpoint failed to answer (docs/hallmarks.md, Invoke)."""

    code = "upstream_failed"
    http_status = 502


class UpstreamUnavailableError(UpstreamError):
    """The gateway that carries prompt routes' calls could not be reached
    (Phase 3, docs/gateway.md, Failure). Assay does not fall back to calling
    the upstream itself: that would skip the gateway's limits."""

    code = "upstream_unavailable"


class GatewayAdminError(AssayError):
    """An admin call to the gateway -- a deployment, a key, a tag budget --
    failed (Phase 3, docs/gateway.md, Under LiteLLM). It never carries the
    gateway's own message, which can name a key."""

    code = "gateway_admin_failed"
    http_status = 502


class PromptNotFoundError(LLMError):
    code = "prompt_not_found"
    http_status = 404


class SafetyViolationError(LLMError):
    code = "safety_violation"
    http_status = 422


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
class AuthenticationError(AssayError):
    code = "authentication_failed"
    http_status = 401


class AuthorizationError(AssayError):
    code = "authorization_failed"
    http_status = 403


class JudgeNotCalibratedError(AssayError):
    """A judge without a calibration that holds cannot produce gating
    evidence (I3, Phase 5)."""

    code = "judge_not_calibrated"
    http_status = 409
