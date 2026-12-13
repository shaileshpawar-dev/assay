"""The online evaluator (Phase 6, docs/online.md): scores live traffic with the
policy's calibrated judge.

The policy's ``gateway.online`` section names a registered ``judge`` artifact.
A fixed share of each prompt route's answered calls, picked by a hash of the
request id, is graded from its trace, and the grade is written back to the
trace's metadata as ``online_score`` (0 to 1) with the judge's identity. The
release controller reads those scores when a canary step ends.

A judge scores only where it may gate (I3): without a calibration that holds
for the call's locale, its calls are left unscored, so a canary held to online
quality cannot advance on the word of an uncalibrated judge.

Grading runs on a thread of its own in the job runner, never in the request
path and never on the heartbeat, which a slow judge would stall.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from assay.core.config import InvokeEndpoint, Settings, get_settings
from assay.core.db import Database, dumps, get_database, loads
from assay.core.exceptions import ConfigurationError, JudgeNotCalibratedError, UpstreamError
from assay.core.logging import get_logger
from assay.core.utils import utcnow
from assay.golden.judges import Complete, Judge, JudgeCalibrations, score
from assay.llmops.online_eval import drift, sampled
from assay.policy.active import active_policy
from assay.policy.spec import OnlineRules
from assay.registry.artifacts import ArtifactKind, ArtifactRepository

logger = get_logger(__name__)

# Calls older than this are no longer graded: their canary step is over.
LOOKBACK = timedelta(hours=24)
# PSI over ten bins is noise on small samples: at 200 a side its expectation on
# an unchanged stream is about 0.09, well under the 0.25 that alerts.
MIN_DRIFT_SAMPLE = 200
MAX_DRIFT_SAMPLE = 1000
DRIFT_SECONDS = 3600
_DRIFT_KEY = "online_drift_at"

PENDING_SQL = (
    "SELECT id, request_id FROM llm_traces WHERE created_at >= ? AND route IS NOT NULL "
    "AND hallmark_id IS NOT NULL AND status = 'ok' AND output_text IS NOT NULL "
    "AND rendered_prompt IS NOT NULL AND (variant IS NULL OR variant <> 'shadow') "
    "AND metadata NOT LIKE '%\"online_%' ORDER BY created_at DESC"
)
TRACE_SQL = "SELECT rendered_prompt, output_text, metadata FROM llm_traces WHERE id = ?"
WRITE_SQL = "UPDATE llm_traces SET metadata = ? WHERE id = ?"
STREAM_SQL = (
    "SELECT rendered_prompt, output_text, metadata FROM llm_traces WHERE route = ? "
    "AND created_at >= ? AND created_at < ? AND status = 'ok' AND output_text IS NOT NULL "
    "AND rendered_prompt IS NOT NULL AND (variant IS NULL OR variant <> 'shadow') "
    "ORDER BY created_at DESC LIMIT ?"
)
ROUTES_SQL = (
    "SELECT DISTINCT route FROM llm_traces WHERE route IS NOT NULL AND created_at >= ?"
)

# A grade and a sentence. A small model at temperature 0 can repeat itself
# without end; cut short, its answer is unreadable and counted as such.
MAX_TOKENS = 400

_JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")
_REFUSAL = re.compile(
    r"\bI(?:'m| am) (?:sorry|unable)|\bI can(?:'t|not) (?:help|assist|answer|provide)"
    r"|申し訳(?:ありません|ございません)|お答えできません|対応できません",
    re.IGNORECASE,
)


def locale_of(text: str) -> str:
    """``ja`` for text with Japanese script in it, else ``en``: the two locales
    Assay calibrates judges in."""
    return "ja" if _JAPANESE.search(text) else "en"


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# The judge
# --------------------------------------------------------------------------- #
def load_judge(
    name: str, settings: Settings, repository: ArtifactRepository | None = None
) -> tuple[Judge, str, InvokeEndpoint]:
    """The newest version of judge ``name``, with the model its endpoint serves
    now: pointing the endpoint at another model makes it another judge (B05)."""
    record = (repository or ArtifactRepository()).latest(ArtifactKind.JUDGE, name)
    if record is None:
        raise ConfigurationError(f"no judge {name!r} is registered")
    spec = record.content
    endpoint = settings.invoke.endpoints.get(spec["endpoint"])
    if endpoint is None:
        raise ConfigurationError(
            f"judge {name!r} calls endpoint {spec['endpoint']!r}, which is not configured"
        )
    judge = Judge(name, endpoint.model, spec["prompt"], tuple(spec["scale"]))
    return judge, spec["endpoint"], endpoint


def completer(name: str, endpoint: InvokeEndpoint, client: httpx.Client) -> Complete:
    """Asks the judge's endpoint, at temperature 0."""
    from assay.gateway.wire import post_chat

    headers = {"Content-Type": "application/json"}
    if endpoint.api_key is not None:
        headers["Authorization"] = f"Bearer {endpoint.api_key.get_secret_value()}"

    def complete(prompt: str) -> str:
        return post_chat(
            client,
            name,
            endpoint.base_url.rstrip("/") + "/chat/completions",
            {
                "model": endpoint.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": MAX_TOKENS,
            },
            headers,
            endpoint.timeout_seconds,
        ).text

    return complete


# --------------------------------------------------------------------------- #
# Scoring live calls
# --------------------------------------------------------------------------- #
@dataclass
class ScoringReport:
    scored: int = 0
    unreadable: int = 0
    # Why calls in a locale were left unscored, by locale.
    refused: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def online_rules(settings: Settings | None = None, db: Database | None = None) -> OnlineRules:
    return active_policy(settings, ArtifactRepository(db)).policy.gateway.online


def score_traces(
    settings: Settings | None = None,
    *,
    db: Database | None = None,
    limit: int = 50,
    stopped: Callable[[], bool] = lambda: False,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
) -> ScoringReport:
    """Grade up to ``limit`` sampled calls that have no grade yet, newest first.

    An answer off the judge's scale is recorded as ``online_error`` and not
    asked again. An endpoint that fails ends the batch, and its calls are tried
    again next time.
    """
    settings, db = settings or get_settings(), db or get_database()
    report = ScoringReport()
    rules = online_rules(settings, db)
    if rules.judge is None:
        return report
    judge, endpoint_name, endpoint = load_judge(rules.judge, settings, ArtifactRepository(db))
    calibrations = JudgeCalibrations(db)
    since = _iso((now or utcnow()) - LOOKBACK)
    allowed: set[str] = set()
    with httpx.Client(transport=transport, follow_redirects=False) as client:
        complete = completer(endpoint_name, endpoint, client)
        for row in db.query(PENDING_SQL, (since,)):
            if stopped() or report.scored + report.unreadable >= limit:
                break
            if not sampled(row["request_id"], rules.sample_rate):
                continue
            trace = db.query_one(TRACE_SQL, (row["id"],))
            if trace is None:
                continue
            locale = locale_of(trace["rendered_prompt"])
            if locale in report.refused:
                continue
            if locale not in allowed:
                try:
                    calibrations.may_gate(judge, locale, min_kappa=rules.min_kappa)
                except JudgeNotCalibratedError as exc:
                    report.refused[locale] = exc.message
                    continue
                allowed.add(locale)
            meta = loads(trace["metadata"], {})
            meta["online_judge"], meta["online_locale"] = judge.identity, locale
            try:
                grade, rationale = score(
                    judge, complete, trace["rendered_prompt"], trace["output_text"]
                )
            except UpstreamError as exc:
                report.error = exc.message
                break
            except ValueError as exc:
                meta["online_error"] = str(exc)[:300]
                report.unreadable += 1
            else:
                meta["online_score"] = judge.scale.index(grade) / (len(judge.scale) - 1)
                meta["online_rationale"] = rationale[:500]
                report.scored += 1
            db.execute(WRITE_SQL, (dumps(meta), row["id"]))
    return report


# --------------------------------------------------------------------------- #
# Drift on live routes
# --------------------------------------------------------------------------- #
def _stream(db: Database, route: str, since: datetime, until: datetime) -> dict[str, Any]:
    rows = db.query(STREAM_SQL, (route, _iso(since), _iso(until), MAX_DRIFT_SAMPLE))
    metas = [loads(r["metadata"], {}) for r in rows]
    return {
        "inputs": [r["rendered_prompt"] for r in rows],
        "lengths": [float(len(r["output_text"])) for r in rows],
        "refusals": [bool(_REFUSAL.search(r["output_text"])) for r in rows],
        "scores": [
            (m["online_judge"], float(m["online_score"])) for m in metas if "online_score" in m
        ],
    }


def route_drift(
    route: str, *, db: Database | None = None, now: datetime | None = None
) -> dict[str, Any]:
    """The route's last day against the six days before it. Judge scores are
    compared only under one judge: grades of two judges differ by the judge."""
    db, now = db or get_database(), now or utcnow()
    day = now - timedelta(days=1)
    current = _stream(db, route, day, now + timedelta(seconds=1))
    reference = _stream(db, route, now - timedelta(days=7), day)
    out: dict[str, Any] = {
        "route": route,
        "reference_calls": len(reference["inputs"]),
        "current_calls": len(current["inputs"]),
        "min_sample": MIN_DRIFT_SAMPLE,
    }
    if min(out["reference_calls"], out["current_calls"]) < MIN_DRIFT_SAMPLE:
        return {**out, "status": "too_few_calls", "alerts": []}
    identity = current["scores"][0][0] if current["scores"] else None
    for side in (reference, current):
        side["scores"] = [s for j, s in side["scores"] if j == identity]
    measured = min(len(reference["scores"]), len(current["scores"])) >= MIN_DRIFT_SAMPLE
    if not measured:
        reference["scores"] = current["scores"] = [0.0, 1.0]  # equal, so never an alert
    report = asdict(drift(reference, current))
    if not measured:
        report["score_psi"] = None
    return {**out, "status": "drift" if report["alerts"] else "stable", **report}


def _claim(db: Database, key: str, seconds: float) -> bool:
    """True for one caller per ``seconds``, across processes."""
    now = utcnow()
    with db.transaction() as tx:
        row = tx.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
        if row is not None and row["value"] > _iso(now - timedelta(seconds=seconds)):
            return False
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, _iso(now)),
        )
    return True


def check_drift(*, db: Database | None = None, now: datetime | None = None) -> list[str]:
    """Raise an alert for each route that drifted. Returns those routes."""
    from assay.monitoring.alerts import get_alert_manager
    from assay.schemas.common import AlertCategory, Severity

    db = db or get_database()
    since = _iso((now or utcnow()) - timedelta(days=1))
    drifted = []
    for row in db.query(ROUTES_SQL, (since,)):
        report = route_drift(row["route"], db=db, now=now)
        if not report["alerts"]:
            continue
        drifted.append(row["route"])
        get_alert_manager().raise_alert(
            Severity.WARNING,
            AlertCategory.DRIFT,
            f"LLM drift on route {row['route']}",
            f"The last day differs from the six before it in: {', '.join(report['alerts'])}",
            context=report,
            dedupe_keys=("route",),
        )
    return drifted


def tick(settings: Settings, stopped: Callable[[], bool] = lambda: False) -> None:
    """One round of the job runner's evaluator thread."""
    db = get_database()
    if online_rules(settings, db).judge is None:
        return
    report = score_traces(settings, db=db, stopped=stopped)
    if report.scored or report.error:
        logger.info("online.scored", extra=report.as_dict())
    if not stopped() and _claim(db, _DRIFT_KEY, DRIFT_SECONDS):
        check_drift(db=db)


# --------------------------------------------------------------------------- #
# The view
# --------------------------------------------------------------------------- #
def judge_status(
    name: str,
    settings: Settings | None = None,
    *,
    min_kappa: float,
    db: Database | None = None,
    locales: Sequence[str] = ("en", "ja"),
) -> dict[str, Any]:
    """Whether the judge may gate in each locale, and why not."""
    settings = settings or get_settings()
    try:
        judge, endpoint_name, _ = load_judge(name, settings, ArtifactRepository(db))
    except ConfigurationError as exc:
        return {"judge": name, "problem": exc.message, "locales": {}}
    calibrations = JudgeCalibrations(db)
    out: dict[str, Any] = {}
    for locale in locales:
        try:
            held = calibrations.may_gate(judge, locale, min_kappa=min_kappa)
        except JudgeNotCalibratedError as exc:
            out[locale] = {"may_gate": False, "why": exc.message}
        else:
            out[locale] = {
                "may_gate": True,
                "kappa": held.kappa,
                "kappa_lower": held.kappa_lower,
                "kappa_upper": held.kappa_upper,
                "n": held.n,
            }
    return {
        "judge": name,
        "model": judge.model,
        "endpoint": endpoint_name,
        "identity": judge.identity,
        "locales": out,
    }
