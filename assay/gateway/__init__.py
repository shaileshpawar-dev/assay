"""The governed gateway (Phase 3, docs/gateway.md).

How calls to prompt routes are carried and held to the policy in force: the
adapters that carry them to an upstream (:mod:`~assay.gateway.contract`, the
``direct`` adapter, and the wire format they share), route budgets,
guardrails and the cap on ``max_tokens``. The release controller, which steps
a canary through its shares, lives with the rest of the release code
(:mod:`assay.release.controller`).
"""
