"""Configuration for the Assay platform.

Resolution order (lowest precedence first):

1. Defaults declared on the pydantic models below.
2. ``configs/<environment>.yaml`` -- environment picked from ``ASSAY_ENV``.
3. ``.env`` file in the project root.
4. Process environment variables, prefixed ``ASSAY_`` and nested with ``__``
   (e.g. ``ASSAY_DRIFT__THRESHOLD=0.25``).

Secrets are never declared with a usable default and are never written to YAML.
They only ever arrive via environment variables.
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

ENV_PREFIX = "ASSAY_"
LEGACY_ENV_PREFIX = "FMOPS_"


def migrate_legacy_env(environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Copy pre-rename ``FMOPS_*`` variables to their ``ASSAY_*`` names.

    For one phase after the rename, a deployment still configured with the old
    prefix keeps working. Each ``FMOPS_X`` is copied to ``ASSAY_X`` unless
    ``ASSAY_X`` is already set -- an explicit new name always wins -- and a
    warning names every variable that still needs renaming. Returns the
    ``ASSAY_*`` names that were filled in.
    """
    environ = os.environ if environ is None else environ
    copied: list[str] = []
    for name in sorted(environ):
        if not name.startswith(LEGACY_ENV_PREFIX):
            continue
        target = ENV_PREFIX + name[len(LEGACY_ENV_PREFIX) :]
        if target not in environ:
            environ[target] = environ[name]
            copied.append(target)
    if copied:
        logging.getLogger(__name__).warning(
            "config.legacy_env_prefix: rename these FMOPS_* variables to ASSAY_*; "
            "the old prefix stops being read after the next phase: %s",
            ", ".join(LEGACY_ENV_PREFIX + c[len(ENV_PREFIX) :] for c in copied),
        )
    return copied


# Before the Settings class below reads ASSAY_ENV_FILE at import time.
migrate_legacy_env()

Environment = Literal["development", "staging", "production", "test"]


class ConfigFileError(Exception):
    """Raised for a malformed configuration file."""


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
class PathsConfig(BaseModel):
    """Filesystem locations. Relative paths resolve against PROJECT_ROOT."""

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    sample_dir: Path = Path("data/sample")
    reference_dir: Path = Path("data/reference")
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("artifacts/models")
    reports_dir: Path = Path("artifacts/reports")
    state_dir: Path = Path("artifacts/state")

    def resolve(self, root: Path = PROJECT_ROOT) -> PathsConfig:
        def _abs(p: Path) -> Path:
            return p if p.is_absolute() else (root / p)

        return PathsConfig(**{k: _abs(Path(v)) for k, v in self.model_dump().items()})

    def ensure(self) -> None:
        for value in self.model_dump().values():
            Path(value).mkdir(parents=True, exist_ok=True)


class DataConfig(BaseModel):
    """The data contract one model is trained and served against.

    The defaults describe the bundled reference use case (loan default). Every
    other model gets its own copy, derived from the dataset it was trained on
    and recorded as the version's signature -- see :mod:`assay.core.signature`.

    ``contract`` decides which of the two worlds applies:

    ``loan_reference``
        The declared reference dataset. Its hand-written validation schema
        (ranges, allowed categories) and its domain feature engineering apply.
    ``inferred``
        A user dataset. Validation checks what can be checked without domain
        knowledge -- presence, types, missingness, duplicates, a usable binary
        target -- and nothing loan-specific ever touches the frame.
    """

    contract: Literal["loan_reference", "inferred"] = "loan_reference"
    # For a target whose two classes are not already 0/1: [negative, positive].
    # Training encodes positive -> 1; serving decodes back to these labels.
    class_labels: list[str] | None = None
    dataset_name: str = "loan_default"
    target_column: str = "default"
    id_column: str = "application_id"
    timestamp_column: str = "application_date"
    numeric_features: list[str] = Field(
        default_factory=lambda: [
            "age",
            "annual_income",
            "loan_amount",
            "loan_term_months",
            "credit_score",
            "debt_to_income",
            "employment_years",
            "num_credit_lines",
            "num_late_payments_12m",
            "credit_utilization",
        ]
    )
    categorical_features: list[str] = Field(
        default_factory=lambda: [
            "employment_type",
            "housing_status",
            "loan_purpose",
            "region",
        ]
    )
    train_rows: int = 8000
    test_size: float = 0.2
    validation_size: float = 0.15
    random_seed: int = 42

    @property
    def feature_columns(self) -> list[str]:
        return [*self.numeric_features, *self.categorical_features]


class ValidationConfig(BaseModel):
    """Thresholds for the data-validation gate."""

    engine: Literal["native", "great_expectations"] = "native"
    max_missing_fraction: float = 0.05
    max_duplicate_fraction: float = 0.01
    max_outlier_fraction: float = 0.05
    outlier_z_threshold: float = 4.0
    min_rows: int = 500
    min_class_fraction: float = 0.02
    max_class_fraction: float = 0.98
    fail_on_warning: bool = False


class TrainingConfig(BaseModel):
    algorithm: Literal[
        "hist_gradient_boosting",
        "random_forest",
        "logistic_regression",
        "xgboost",
        "lightgbm",
    ] = "hist_gradient_boosting"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    cv_folds: int = 3
    class_weight_balanced: bool = True
    max_train_seconds: int = 1800


# Defaults for list/dict fields whose element type is a Literal union. An
# inline `default_factory=lambda: [...]` infers list[str], which is wider than
# the field, so name them once with the type spelled out.
AlertSinkName = Literal["log", "database", "file", "webhook", "sns"]
RetrainingTriggerName = Literal["drift", "performance", "schedule", "manual", "volume"]

_DEFAULT_SEARCH_SPACE: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 20],
    "learning_rate": [0.01, 0.05, 0.1],
}
_DEFAULT_ALERT_SINKS: list[AlertSinkName] = ["log", "database"]
_DEFAULT_RETRAINING_TRIGGERS: list[RetrainingTriggerName] = ["drift", "performance", "manual"]


class TuningConfig(BaseModel):
    enabled: bool = True
    backend: Literal["local_random", "local_grid", "sagemaker"] = "local_random"
    max_trials: int = 12
    metric: str = "roc_auc"
    direction: Literal["maximize", "minimize"] = "maximize"
    n_jobs: int = 1
    search_space: dict[str, list[Any]] = Field(
        default_factory=lambda: _DEFAULT_SEARCH_SPACE.copy()
    )


class ApprovalConfig(BaseModel):
    """The gate between 'training finished' and 'eligible for production'."""

    enabled: bool = True
    min_f1: float = 0.60
    min_roc_auc: float = 0.70
    min_precision: float = 0.0
    min_recall: float = 0.0
    max_inference_latency_ms: float = 250.0
    require_clean_validation: bool = True
    max_drift_score: float = 0.30
    comparison_metric: str = "roc_auc"
    min_improvement: float = 0.005
    require_manual_approval: bool = False


class DeploymentConfig(BaseModel):
    provider: Literal["local", "sagemaker"] = "local"
    strategy: Literal["blue_green", "canary", "shadow", "direct"] = "blue_green"
    endpoint_name: str = "assay-loan-default"
    canary_steps: list[int] = Field(default_factory=lambda: [10, 25, 50, 100])
    canary_step_seconds: int = 30
    canary_min_requests_per_step: int = 20
    canary_max_error_rate: float = 0.05
    canary_max_latency_ms: float = 400.0
    shadow_sample_rate: float = 1.0
    auto_rollback: bool = True
    health_check_failures_before_rollback: int = 3
    instance_type: str = "ml.m5.large"
    instance_count: int = 1


class DriftConfig(BaseModel):
    enabled: bool = True
    engine: Literal["native", "evidently"] = "native"
    threshold: float = 0.20
    psi_threshold: float = 0.20
    ks_p_value: float = 0.05
    chi2_p_value: float = 0.05
    min_samples: int = 200
    reference_window: int = 5000
    detection_window: int = 1000
    numeric_bins: int = 10
    dataset_drift_share: float = 0.30


class MonitoringConfig(BaseModel):
    metrics_enabled: bool = True
    metrics_namespace: str = "assay"
    cloudwatch_enabled: bool = False
    cloudwatch_namespace: str = "Assay"
    resource_sample_seconds: int = 15
    # Counting open file descriptors enumerates every OS handle (~1.8s on
    # Windows). Useful when hunting a descriptor leak, far too slow for a
    # request path, so it is opt-in and only the background sampler uses it.
    sample_open_files: bool = False
    latency_slo_ms: float = 250.0
    error_rate_slo: float = 0.02
    log_predictions: bool = True
    prediction_log_sample_rate: float = 1.0


class AlertConfig(BaseModel):
    enabled: bool = True
    sinks: list[AlertSinkName] = Field(default_factory=lambda: _DEFAULT_ALERT_SINKS.copy())
    webhook_url: str | None = None
    sns_topic_arn: str | None = None
    dedupe_window_seconds: int = 300


class JobsConfig(BaseModel):
    """Background execution of training, AutoML, retraining and deployments."""

    # Jobs allowed to run at once, across every process sharing the database.
    max_running: int = Field(default=1, ge=1, le=16)
    poll_seconds: float = Field(default=1.0, gt=0)
    heartbeat_seconds: float = Field(default=10.0, gt=0)
    # A running job whose worker has not heartbeated for this long is failed.
    stale_after_seconds: float = Field(default=60.0, gt=0)
    # Running jobs are asked to stop after this long (0 disables the limit).
    max_runtime_minutes: int = Field(default=120, ge=0)
    max_log_lines: int = Field(default=2000, ge=10)
    # Execute in the submitting thread instead of a worker. Tests and one-shot
    # CLI runs use this; a server never should.
    inline: bool = False


class AutomationConfig(BaseModel):
    """The scheduled drift-scan / retraining-trigger / watchdog pass."""

    enabled: bool = True
    interval_minutes: int = Field(default=15, ge=0)


class RetrainingConfig(BaseModel):
    enabled: bool = True
    triggers: list[RetrainingTriggerName] = Field(
        default_factory=lambda: _DEFAULT_RETRAINING_TRIGGERS.copy()
    )
    min_new_samples: int = 500
    performance_drop_tolerance: float = 0.05
    schedule_cron: str = "0 3 * * 1"
    cooldown_minutes: int = 60
    auto_deploy_if_better: bool = True


class LLMConfig(BaseModel):
    provider: Literal["mock", "bedrock", "gemini", "openai_compatible", "anthropic"] = "mock"
    model: str = "mock-small"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_seconds: float = 60.0
    max_retries: int = 2
    prompt_dir: Path = Path("assay/llmops/prompts/library")
    default_prompt: str = "support_summarizer"
    default_prompt_version: str | None = None
    safety_enabled: bool = True
    safety_block_on_violation: bool = True
    eval_dataset_dir: Path = Path("data/sample/llm")
    pricing: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {
            "mock-small": {"input": 0.0, "output": 0.0},
            "anthropic.claude-3-5-haiku-20241022-v1:0": {"input": 0.80, "output": 4.00},
            "anthropic.claude-sonnet-4-20250514-v1:0": {"input": 3.00, "output": 15.00},
            "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
            "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        }
    )
    daily_cost_budget_usd: float = 25.0
    monthly_cost_budget_usd: float = 500.0


class AWSConfig(BaseModel):
    enabled: bool = False
    region: str = "us-east-1"
    s3_bucket: str | None = None
    s3_prefix: str = "assay"
    ecr_repository: str | None = None
    sagemaker_role_arn: str | None = None
    sagemaker_endpoint_name: str | None = None
    sagemaker_training_image: str | None = None
    sagemaker_instance_type: str = "ml.m5.large"
    bedrock_region: str | None = None


class TrackingConfig(BaseModel):
    backend: Literal["mlflow", "local"] = "mlflow"
    tracking_uri: str | None = None
    registry_uri: str | None = None
    experiment_name: str = "assay-loan-default"
    registry_backend: Literal["local", "mlflow"] = "local"
    registered_model_name: str = "loan_default_classifier"


Role = Literal["viewer", "engineer", "approver"]


class ApiKey(BaseModel):
    """One shared-secret key and what it may do.

    Keys arrive only through the environment (``ASSAY_SECURITY__API_KEYS`` as a
    JSON list), never through YAML or git.
    """

    model_config = ConfigDict(extra="forbid")

    key: SecretStr
    role: Role = "engineer"
    # Recorded as the actor in the audit log; the key itself never is.
    name: str = ""


class SecurityConfig(BaseModel):
    auth_backend: Literal["none", "api_key"] = "none"
    api_keys: list[ApiKey] = Field(default_factory=list)
    api_key_header: str = "X-API-Key"
    # Reads without a key. The console and the public demo depend on it; writes
    # always need a key when auth_backend is api_key.
    anonymous_read: bool = True
    audit_log_enabled: bool = True
    cors_allow_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_request_bytes: int = 2_000_000
    max_batch_rows: int = 1000
    # Loading an uploaded pickle runs arbitrary code, so uploads are off unless
    # a profile turns them on or the caller presents the upload token.
    allow_model_upload: bool = False
    model_upload_token: str | None = None

    @field_validator("api_keys", mode="before")
    @classmethod
    def _plain_keys_are_approvers(cls, value: Any) -> Any:
        """A bare string is a key with every permission -- what a key meant
        before roles existed -- so older deployments keep working."""
        if isinstance(value, list):
            return [{"key": v, "role": "approver"} if isinstance(v, str) else v for v in value]
        return value


class ReleaseConfig(BaseModel):
    """Hallmarks and routes (Phase 2, docs/hallmarks.md)."""

    # The key hallmarks are signed with: PKCS#8 PEM from a secret store
    # (ASSAY_RELEASE__SIGNING_KEY), else this file -- relative to the state
    # directory -- generated on first use. Never in YAML, never in git.
    signing_key: SecretStr | None = None
    signing_key_path: Path = Path("keys/hallmark-ed25519.pem")
    # Public keys (base64, raw Ed25519) trusted besides those in the key
    # directory: the old halves of keys rotated in a secret store.
    trusted_public_keys: list[str] = Field(default_factory=list)
    # How long a serving process trusts a hallmark check before repeating it.
    cache_seconds: float = Field(default=2.0, ge=0, le=60)
    # How often the job runner's heartbeat re-checks every valid hallmark's
    # dependencies (docs/hallmarks.md, Staleness); 0 turns the sweep off.
    sweep_seconds: float = Field(default=60.0, ge=0, le=86_400)

    def key_path(self, state_dir: Path) -> Path:
        path = Path(self.signing_key_path)
        return path if path.is_absolute() else Path(state_dir) / path


class InvokeEndpoint(BaseModel):
    """An OpenAI-compatible chat-completions endpoint: Ollama, vLLM, LiteLLM."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(pattern=r"^https?://[^\s/]+(/[^\s]*)?$")
    model: str = Field(min_length=1, max_length=200)
    # For an endpoint that needs one; set with ASSAY_INVOKE__ENDPOINTS, never in YAML.
    api_key: SecretStr | None = None
    # The longest a whole answer may take, streamed or not.
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    # Ask for the answer as a stream, to time its first token (Phase 3,
    # docs/gateway.md). Set false for an endpoint that cannot stream; its
    # calls then record no time to first token. Not part of what a hallmark
    # binds: it changes how an answer arrives, not which model gives it.
    stream: bool = True
    # Under the litellm adapter: the environment variable that holds this
    # endpoint's key on the gateway's side. A deployment names the variable
    # (os.environ/<name>); the key itself is never written into the gateway.
    gateway_key_env: str | None = Field(
        default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )


class InvokeConfig(BaseModel):
    """Where prompt routes send their calls (Phase 2, docs/hallmarks.md, Invoke).

    Endpoints come only from configuration, never from a request, so the API
    cannot be pointed at an arbitrary URL.
    """

    endpoints: dict[str, InvokeEndpoint] = Field(default_factory=dict)
    # The endpoint each prompt route calls; a route not listed calls the default.
    routes: dict[str, str] = Field(default_factory=dict)
    default_endpoint: str | None = None

    def endpoint_for(self, route: str) -> tuple[str, InvokeEndpoint] | None:
        """The endpoint a route calls, by name, or None when none is configured."""
        name = self.routes.get(route, self.default_endpoint)
        if name is None or name not in self.endpoints:
            return None
        return name, self.endpoints[name]


class LiteLLMConfig(BaseModel):
    """The LiteLLM proxy the ``litellm`` adapter calls (docs/gateway.md, Under
    LiteLLM). Both keys come from the environment, never from YAML:
    ``ASSAY_GATEWAY__LITELLM__SERVICE_KEY`` and ``..._MASTER_KEY``.

    A call's timeout and whether it streams are still the hallmark's
    endpoint's (``invoke.endpoints``): the gateway carries the call to that
    endpoint, whose limits do not change on the way.
    """

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(
        default="http://127.0.0.1:4000", pattern=r"^https?://[^\s/]+(/[^\s]*)?$"
    )
    # Assay's service key: a virtual key whose models are the access group.
    # It is the only key Assay calls with.
    service_key: SecretStr | None = None
    # The master key, for admin calls only: deployments, keys and tags.
    master_key: SecretStr | None = None
    # The access group every governed deployment is in.
    access_group: str = Field(default="assay-governed", min_length=1, max_length=100)
    # The longest an admin call (deployments, keys, tags) may take.
    admin_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    # The content-filter guardrail rendered from the policy, as the proxy's
    # config names it; each call names it. None: no guardrail is installed.
    guardrail_name: str | None = Field(
        default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$"
    )


class GatewayConfig(BaseModel):
    """What carries prompt routes' calls (Phase 3, docs/gateway.md, Adapters).

    ``direct`` calls the endpoint in ``invoke.endpoints`` itself, as in Phase
    2. ``litellm`` calls the LiteLLM proxy, to one deployment per hallmark.
    Under both, Assay holds each call to the policy's budget and guardrails
    at its own invoke boundary first.
    """

    model_config = ConfigDict(extra="forbid")

    adapter: Literal["direct", "litellm"] = "direct"
    litellm: LiteLLMConfig = Field(default_factory=LiteLLMConfig)


HubSourceName = Literal["huggingface", "kaggle", "openml"]
HubLicenceClass = Literal[
    "permissive",
    "share_alike",
    "restricted_use",
    "non_commercial",
    "no_derivatives",
    "unknown",
]


class HubConfig(BaseModel):
    """The model and dataset hub (docs/hub.md).

    Credentials are not here: a Hugging Face token and a Kaggle key are
    secrets, read from the environment only (``HF_TOKEN``, ``KAGGLE_USERNAME``,
    ``KAGGLE_KEY``, or the ``ASSAY_`` forms of them).
    """

    # Where imports land; by default ``<artifacts_dir>/hub``.
    hub_dir: Path | None = None
    sources: list[HubSourceName] = Field(
        default_factory=lambda: list[HubSourceName](["huggingface", "kaggle", "openml"])
    )
    # Licence classes an engineer may import without an approver's exception.
    allowed_licence_classes: list[HubLicenceClass] = Field(
        default_factory=lambda: list[HubLicenceClass](
            ["permissive", "share_alike", "restricted_use"]
        )
    )
    max_import_mb: int = Field(default=4096, ge=1, le=200_000)
    max_files: int = Field(default=200, ge=1, le=10_000)
    # A tabular file larger than this is kept but not loaded as a dataset.
    max_dataset_mb: int = Field(default=200, ge=1, le=10_000)
    timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    search_limit: int = Field(default=20, ge=1, le=100)


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"  # noqa: S104 - container binding, see docs/deployment.md
    port: int = 8000
    workers: int = 1
    root_path: str = ""
    docs_enabled: bool = True


# --------------------------------------------------------------------------- #
# YAML settings source
# --------------------------------------------------------------------------- #
class YamlConfigSource(PydanticBaseSettingsSource):
    """Loads ``configs/<ASSAY_ENV>.yaml`` as a pydantic-settings source."""

    def __init__(self, settings_cls: type[BaseSettings], path: Path) -> None:
        super().__init__(settings_cls)
        self._path = path
        self._data: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._data is None:
            if self._path.is_file():
                loaded = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
                if not isinstance(loaded, dict):
                    raise ConfigFileError(
                        f"{self._path} must contain a YAML mapping at the top level"
                    )
                self._data = loaded
            else:
                self._data = {}
        return self._data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._load().get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._load()


# --------------------------------------------------------------------------- #
# Root settings
# --------------------------------------------------------------------------- #
class Settings(BaseSettings):
    """Root configuration object. Obtain via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="ASSAY_",
        env_nested_delimiter="__",
        env_file=os.environ.get("ASSAY_ENV_FILE", str(PROJECT_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Environment = "development"
    service_name: str = "assay"
    version: str = "1.0.0"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    git_commit: str = "unknown"
    database_url: str | None = None

    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    alerts: AlertConfig = Field(default_factory=AlertConfig)
    retraining: RetrainingConfig = Field(default_factory=RetrainingConfig)
    jobs: JobsConfig = Field(default_factory=JobsConfig)
    automation: AutomationConfig = Field(default_factory=AutomationConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    aws: AWSConfig = Field(default_factory=AWSConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    release: ReleaseConfig = Field(default_factory=ReleaseConfig)
    invoke: InvokeConfig = Field(default_factory=InvokeConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    hub: HubConfig = Field(default_factory=HubConfig)

    # --- secrets: env-only, never persisted ------------------------------- #
    aws_access_key_id: SecretStr | None = None
    aws_secret_access_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        env_name = os.environ.get("ASSAY_ENV", "development")
        yaml_path = Path(
            os.environ.get("ASSAY_CONFIG_FILE", str(CONFIG_DIR / f"{env_name}.yaml"))
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSource(settings_cls, yaml_path),
            file_secret_settings,
        )

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        object.__setattr__(self, "paths", self.paths.resolve())
        return self

    # --- derived helpers --------------------------------------------------- #
    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def db_path(self) -> Path:
        if self.database_url:
            return Path(self.database_url)
        return self.paths.state_dir / "assay.db"

    @property
    def mlflow_tracking_uri(self) -> str:
        """Tracking store URI.

        Defaults to a local SQLite database rather than the ``file:`` store:
        MLflow 3.x put the filesystem backend into maintenance mode, and a
        SQL backend is also the shape used in production (RDS/Postgres), so
        local and deployed behaviour stay the same.
        """
        if self.tracking.tracking_uri:
            return self.tracking.tracking_uri
        mlruns = self.paths.artifacts_dir / "mlruns"
        mlruns.mkdir(parents=True, exist_ok=True)
        db_file = (mlruns / "mlflow.db").resolve()
        return f"sqlite:///{db_file.as_posix()}"

    @property
    def mlflow_artifact_root(self) -> str:
        """Where MLflow writes run artifacts (S3 when AWS is enabled)."""
        if self.aws.enabled and self.aws.s3_bucket:
            return f"s3://{self.aws.s3_bucket}/{self.aws.s3_prefix}/mlflow-artifacts"
        root = (self.paths.artifacts_dir / "mlruns" / "artifacts").resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root.as_uri()

    @property
    def mlflow_registry_uri(self) -> str:
        return self.tracking.registry_uri or self.mlflow_tracking_uri

    def resolved_prompt_dir(self) -> Path:
        p = Path(self.llm.prompt_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolved_llm_eval_dir(self) -> Path:
        p = Path(self.llm.eval_dataset_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def redacted(self) -> dict[str, Any]:
        """Config dump safe to log or return over the API."""
        data = self.model_dump(mode="json")
        for key in (
            "aws_access_key_id",
            "aws_secret_access_key",
            "anthropic_api_key",
            "google_api_key",
            "openai_api_key",
        ):
            if data.get(key) is not None:
                data[key] = "***redacted***"
        if data.get("alerts", {}).get("webhook_url"):
            data["alerts"]["webhook_url"] = "***redacted***"
        security = data.get("security", {})
        if security.get("model_upload_token"):
            security["model_upload_token"] = "***redacted***"  # noqa: S105 - placeholder
        security["api_keys"] = [
            {"name": k.get("name", ""), "role": k.get("role"), "key": "***redacted***"}
            for k in security.get("api_keys", [])
        ]
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the cache and re-read configuration (used by tests and the CLI)."""
    get_settings.cache_clear()
    return get_settings()
