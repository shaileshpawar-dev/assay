"""Chaos scenarios (Phase 8): each recovers, and its recovery time is checked.

Other scenarios live with their subjects: a corrupted artifact (B03, B15 in
tests/bypass), the gateway refusing promotions while down and the sweep
repairing after (tests/unit/test_gateway_deployments.py), and an expired
judge calibration (tests/unit/test_judges.py).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import httpx
from pydantic import SecretStr

from assay.core.config import GatewayConfig, JobsConfig, LiteLLMConfig
from assay.core.db import Database
from assay.core.exceptions import UpstreamUnavailableError
from assay.gateway.deployments import GatewayDeployments
from assay.gateway.fake_litellm import FakeLiteLLM
from assay.jobs.runner import JobRunner
from assay.jobs.store import JobStore

RECOVERY_BUDGET_MS = 2000


def test_a_worker_killed_mid_job_is_recovered(settings, tmp_path):
    store = JobStore(Database(tmp_path / "jobs.db"))
    runner = JobRunner(
        settings.model_copy(update={"jobs": JobsConfig(inline=False, stale_after_seconds=1)}),
        store,
    )
    job = store.create("test_ok", {})
    store.claim_next(1)  # the worker takes it, then dies: no more heartbeats
    old = (datetime.now(UTC) - timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    store.db.execute("UPDATE jobs SET heartbeat_at = ? WHERE id = ?", (old, job["id"]))

    started = time.perf_counter()
    recovered = runner.recover()
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert recovered == 1 and store.get(job["id"])["status"] == "failed"
    assert elapsed_ms < RECOVERY_BUDGET_MS


def test_a_restarted_database_keeps_what_was_committed(tmp_path):
    path = tmp_path / "assay.db"
    first = JobStore(Database(path))
    job = first.create("test_ok", {"n": 1})
    del first  # the process goes away

    started = time.perf_counter()
    again = JobStore(Database(path))
    found = again.get(job["id"])
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert found is not None and found["status"] == "queued"
    assert elapsed_ms < RECOVERY_BUDGET_MS


def test_a_killed_gateway_is_reported_and_reconciling_recovers_when_it_returns(
    settings, monkeypatch, clean_singletons
):
    master = "sk-" + "master-" + "m" * 12
    fake = FakeLiteLLM(master_key=master)
    down = {"now": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if down["now"]:
            raise httpx.ConnectError("killed", request=request)
        return fake(request)

    monkeypatch.setattr(
        settings,
        "gateway",
        GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url="http://litellm.test", master_key=SecretStr(master)
            ),
        ),
    )
    service = GatewayDeployments(settings, transport=httpx.MockTransport(handler))
    try:
        service.reconcile()
        raise AssertionError("a killed gateway must be reported")
    except UpstreamUnavailableError:
        pass

    down["now"] = False
    started = time.perf_counter()
    report = service.reconcile()
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert report.problems == () and elapsed_ms < RECOVERY_BUDGET_MS
    service.close()
    fake.close()
