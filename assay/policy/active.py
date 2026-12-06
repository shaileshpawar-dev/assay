"""The policy the approval gate decides under.

Phase 1 has one gate policy: the newest version of the policy named
``default``. Until one is registered, the gate decides under the policy
derived from the profile's ``approval:`` block -- the thresholds each
environment used before policies existed -- so registering nothing changes
nothing. Either way, every decision records the policy's name, version and
digest (:class:`~assay.schemas.evaluation.PolicyReference`). Phase 2 resolves
a policy per route and stage. Design: ``docs/artifacts.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from assay.core.config import ApprovalConfig, Settings, get_settings
from assay.core.digest import digest_json
from assay.core.exceptions import ArtifactConflictError, ConfigurationError, PolicyError
from assay.policy.spec import Policy, parse_policy
from assay.registry.artifacts import ArtifactKind, ArtifactRepository
from assay.schemas.evaluation import PolicyReference

# The policy name the Phase 1 gate reads. Other names can be registered and
# read, and gate nothing until Phase 2 routes name them.
GATE_POLICY = "default"


def decision_digest(policy: Policy) -> str:
    """The digest of the rules a release decision is held to: the policy's
    content without its ``gateway`` section (docs/gateway.md, Policy). For a
    policy whose gateway section holds its defaults -- every policy derived
    from a profile's thresholds -- it is the policy's own digest."""
    return digest_json(ArtifactKind.POLICY.value, policy.decision_content())


@dataclass(frozen=True)
class ActivePolicy:
    """A policy together with the reference a decision records for it."""

    policy: Policy
    reference: PolicyReference

    @property
    def config(self) -> ApprovalConfig:
        return self.policy.approval_config()

    @property
    def decision_digest(self) -> str:
        return decision_digest(self.policy)

    def thresholds(self) -> dict[str, Any]:
        """The gate's thresholds as the console and decision records show them."""
        return self.config.model_dump(mode="json")

    @classmethod
    def derived(
        cls, config: ApprovalConfig, source: Literal["profile", "explicit"] = "profile"
    ) -> ActivePolicy:
        """The policy a set of approval thresholds amounts to, unregistered.

        Its digest is the one registering the same policy would give, so a
        decision made under the profile can be matched to a registered copy.
        """
        try:
            policy = Policy.from_approval_config(config)
        except PolicyError as exc:
            raise ConfigurationError(
                f"the {source} approval thresholds are not a valid policy: {exc.message}",
                **exc.details,
            ) from None
        return cls(
            policy,
            PolicyReference(
                name=GATE_POLICY if source == "profile" else None,
                version=None,
                digest=digest_json(ArtifactKind.POLICY.value, policy.content()),
                source=source,
            ),
        )


def active_policy(
    settings: Settings | None = None, repository: ArtifactRepository | None = None
) -> ActivePolicy:
    """The gate's policy now: the newest registered ``default``, else the profile's."""
    settings = settings or get_settings()
    record = (repository or ArtifactRepository()).latest(ArtifactKind.POLICY, GATE_POLICY)
    if record is None:
        return ActivePolicy.derived(settings.approval)
    if not record.verify():
        # A gate must not run under rules that are not the ones recorded.
        raise ArtifactConflictError(
            f"the record of {record.key} no longer matches its digest; the gate will "
            "not decide under it",
            digest=record.digest,
        )
    return ActivePolicy(
        parse_policy(record.content),
        PolicyReference(
            name=record.name, version=record.version, digest=record.digest, source="registered"
        ),
    )
