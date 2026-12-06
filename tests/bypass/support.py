"""Helpers for the bypass matrix tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
PROMPT_ROUTE = "support/summary"


def model_hallmark(name, version, stage="production"):
    from assay.release.decisions import HallmarkRequest, get_decision_service

    return get_decision_service().request(
        HallmarkRequest(kind="model", name=name, version=version, stage=stage), actor="test"
    )


def twin(registry, name, version):
    """A new version of the same file, with its own artifact record."""
    from assay.core.storage import resolve_uri_to_local
    from assay.registry.artifacts import record_model_version

    live = registry.get(name, version)
    copy = registry.register(name, live.artifact_uri, metrics=live.metrics)
    record_model_version(copy, resolve_uri_to_local(live.artifact_uri))
    return copy.version


class Upstream:
    """An OpenAI-compatible endpoint, answering the way the stub server does
    unless ``answer`` says otherwise."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answer: Callable[[httpx.Request], httpx.Response] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        from assay.llmops.stub_upstream import reply

        self.requests.append(request)
        if self.answer is not None:
            return self.answer(request)
        status, body = reply(json.loads(request.content))
        return httpx.Response(status, json=body)


def register_prompt(repo, **changes):
    from assay.registry.kinds import register_artifact

    record, _ = register_artifact(
        repo, "prompt", "support-summary", {**PROMPT, **changes}, author="alice"
    )
    return record


def prompt_hallmark(version, stage="production"):
    from assay.release.decisions import HallmarkRequest, get_decision_service

    return get_decision_service().request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=version,
            stage=stage,
            golden_set="support-triage",
        ),
        actor="bob",
    )
