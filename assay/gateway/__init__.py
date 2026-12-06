"""The governed gateway (Phase 3, docs/gateway.md).

How calls to prompt routes are run under the policy in force: route budgets,
guardrails and the cap on ``max_tokens`` -- and, later in Phase 3, the
release controller and the adapters that carry calls to an upstream.
"""
