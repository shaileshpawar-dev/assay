"""The control-plane console: structure, honesty, and self-containment.

These assert the properties the redesign is *for*, not its styling. A CSS
change should never fail them; dropping a capability, inventing a number, or
reaching for a CDN should.
"""

from __future__ import annotations

import re

CSS_URL = re.compile(r"url\(\s*([a-zA-Z0-9+.-]+):")


def _assets(api_client) -> dict[str, str]:
    """Every asset the console shell references, by path."""
    page = api_client.get("/dashboard")
    assert page.status_code == 200
    out = {"/dashboard": page.text}
    refs = re.findall(r'src="(/static/js/[^"]+)"', page.text)
    refs += re.findall(r'href="(/static/css/[^"]+)"', page.text)
    for path in refs:
        r = api_client.get(path)
        assert r.status_code == 200, f"console references {path} but it is not served"
        out[path] = r.text
    return out


def _joined(api_client) -> str:
    return "\n".join(_assets(api_client).values())


# --------------------------------------------------------------------------- #
# Self-containment
# --------------------------------------------------------------------------- #
def test_typefaces_are_embedded_not_fetched(api_client):
    """The console must render correctly with no egress.

    The container has no guaranteed outbound network. A webfont loaded from a
    CDN would fail open into an unstyled console in exactly the environment
    this is meant to run in, so the faces are embedded as data URIs.
    """
    assets = _assets(api_client)
    css = {p: t for p, t in assets.items() if p.endswith(".css")}
    assert css, "the console loads no stylesheet"

    faces = sum(t.count("@font-face") for t in css.values())
    assert faces >= 3, f"expected embedded font faces, found {faces}"

    for path, text in css.items():
        schemes = set(CSS_URL.findall(text))
        assert schemes <= {"data"}, f"{path} loads a font or image over {schemes - {'data'}}"


def test_console_ships_no_external_resource_in_any_asset(api_client):
    """Restates the no-egress guarantee over scripts *and* stylesheets."""
    body = _joined(api_client)
    for marker in ("https://", "http://", "//cdn", "integrity="):
        assert marker not in body, f"console references an external resource: {marker}"


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #
def test_signature_components_exist_and_are_used(api_client):
    """The six components the redesign is built from.

    Each renders from an API response; a component that exists but is never
    called would mean a page quietly went back to a generic table.
    """
    body = _joined(api_client)
    for fn in (
        "healthStrip",
        "lifecycleRail",
        "promotionRail",
        "versionRail",
        "evidenceTable",
        "attentionQueue",
    ):
        assert f"function {fn}(" in body, f"{fn} is not defined"
        # Defined once, called at least once somewhere else.
        assert body.count(f"{fn}(") >= 2, f"{fn} is defined but never used"


def test_model_version_is_addressable(api_client):
    """#/models/:version -- the version is the primary object.

    The router has to split a path segment for this to work at all; without it
    every model link silently falls back to the index.
    """
    body = _joined(api_client)
    assert "function routeParam(" in body, "the router cannot read a path parameter"
    assert "#/models/${" in body, "nothing links to a specific version"
    for tab in ("overview", "versions", "evaluation", "deployments", "observability", "audit"):
        assert f'"{tab}"' in body, f"the model page has no {tab} tab"


def test_rejected_versions_stay_visibly_rejected(api_client):
    """The registry must not look artificially green.

    A rejected candidate is the most informative thing a lineage strip can
    show, and the easiest thing for a redesign to quietly drop.
    """
    body = _joined(api_client)
    assert "rejected" in body
    assert ".vrail a.rejected" in body, "the version rail has no rejected styling"


# --------------------------------------------------------------------------- #
# Honesty
# --------------------------------------------------------------------------- #
def test_runtime_page_does_not_claim_cloud_introspection(api_client):
    """ "Runtime", not "Infrastructure".

    The page can read the process; it cannot read AWS. The distinction is the
    whole reason the destination was renamed.
    """
    body = _joined(api_client)
    assert "PAGES.runtime =" in body
    assert '["runtime","Runtime"' in body
    assert "Documented architecture" in body, "topology is not labelled as documented"
    assert "Documented, not probed" in body
    assert "no AWS introspection" in body


def test_incidents_page_states_its_real_scope(api_client):
    """Alerts are not an incident-management system, and the page says so."""
    body = _joined(api_client)
    assert "PAGES.incidents =" in body
    assert "no assignment" in body, "the incidents page overstates its lifecycle"


def test_approvals_page_reads_the_recorded_decision_history(api_client):
    """Gate decisions are persisted, and the page shows them from the API.

    It once had to admit there was no decision history. There is now one --
    every automated verdict and human sign-off -- and the page must read it
    rather than reconstruct it in the browser.
    """
    body = _joined(api_client)
    assert "PAGES.gates =" in body
    assert "/api/v1/models/decisions" in body
    assert "/api/v1/models/pending" in body

    decisions = api_client.get("/api/v1/models/decisions")
    assert decisions.status_code == 200
    assert isinstance(decisions.json()["decisions"], list)
    pending = api_client.get("/api/v1/models/pending")
    assert pending.status_code == 200


def test_absent_baseline_is_not_rendered_as_a_zero_score(api_client):
    """``baseline_score: 0`` from evaluate-gate is a sentinel, not a measurement.

    When no production model exists the comparison reports a baseline of zero
    and says so in ``reason``. Rendering that as 0.0000 would invent a champion
    that scored nothing, and the improvement derived from it is meaningless.
    """
    body = _joined(api_client)
    assert "noIncumbent" in body, "the no-incumbent case is not handled"
    assert "no production model exists" in body, "the backend's own reason is not read"


def test_live_metrics_are_not_attributed_to_a_non_serving_version(api_client):
    """Service metrics are endpoint-wide, not per-version."""
    body = _joined(api_client)
    assert "IS NOT SERVING TRAFFIC" in body
    assert "not per model version" in body


# --------------------------------------------------------------------------- #
# Consistency and craft
# --------------------------------------------------------------------------- #
def test_run_status_has_exactly_one_colour_map(api_client):
    """The same state must not be a different colour on a different page.

    There were three helpers -- automlStatusBadge, runStatusBadge and
    statusBadge -- and a `rejected` run rendered grey on AutoML, amber on
    Training and red in the guided workflow.
    """
    body = _joined(api_client)
    assert "function runStatusBadge(" in body
    assert body.count("function runStatusBadge(") == 1, "more than one status map"
    for gone in ("function automlStatusBadge(", "function statusBadge("):
        assert gone not in body, f"{gone} is back; state colour will diverge again"
    assert "const RUN_STATE" in body


def test_icons_are_svg_not_glyphs(api_client):
    """One icon system, drawn rather than borrowed from a font.

    Glyph characters resolved differently per platform, sat on inconsistent
    baselines, and one of them was a heart labelling the Runtime page.
    """
    body = _joined(api_client)
    assert "function icon(" in body and "ICON_PATHS" in body
    assert 'stroke-width="1.75"' in body, "icons no longer share one stroke weight"
    # Nav entries name an icon, not a character.
    for pid, name in (("overview", "grid"), ("runtime", "server"), ("models", "layers")):
        assert f'["{pid}",' in body
        assert f'"{name}"' in body, f"{pid} has no {name} icon"


def test_tables_support_sorting_and_filtering(api_client):
    """Scanning is the point of a control plane; sorting is how you scan."""
    body = _joined(api_client)
    assert "function wireTables(" in body
    assert "aria-sort=" in body, "sorted columns are not announced"
    assert 'scope="col"' in body, "table headers are not scoped"
    assert "data-tfilter" in body and "data-tsort" in body


def test_command_palette_navigates_and_claims_no_search_backend(api_client):
    """A palette over existing routes, not a pretend search API.

    There is no search endpoint in this platform, and the empty state says so
    rather than implying results are missing.
    """
    body = _joined(api_client)
    assert "function openPalette(" in body
    assert "aria-keyshortcuts" in body
    assert "does not search" in body, "the palette overstates what it can find"
    # It must not invent an endpoint.
    assert "/api/v1/search" not in body


def test_copy_to_clipboard_has_a_plain_http_fallback(api_client):
    """The deployed console is served over HTTP, where navigator.clipboard is
    unavailable -- so the fallback is the path that actually runs."""
    body = _joined(api_client)
    assert "function copyable(" in body
    assert "navigator.clipboard" in body
    assert "execCommand" in body, "no fallback for a non-secure context"
    assert "Could not copy" in body, "a failed copy is silent"


def test_overlays_trap_focus(api_client):
    """Tab must not walk out of an open dialog into the page behind it."""
    body = _joined(api_client)
    assert "function trapFocus(" in body
    assert 'role="dialog"' in body and 'aria-modal="true"' in body


def test_workflow_is_split_and_every_module_is_served(api_client):
    """The guided workflow was one 1,700-line file."""
    page = api_client.get("/dashboard").text
    for mod in ("project.js", "project-steps.js", "project-wire.js"):
        assert f"/static/js/pages/{mod}" in page, f"{mod} is not loaded"
        assert api_client.get(f"/static/js/pages/{mod}").status_code == 200
    body = _joined(api_client)
    # The step map must resolve lazily: the renderers load after project.js.
    assert "function stepRenderer(" in body
    assert "const STEP_RENDER" not in body


def test_metrics_window_uses_the_parameter_the_api_accepts(api_client):
    """window_minutes is the only time parameter monitoring takes."""
    from assay.api.routes import monitoring  # noqa: F401

    spec = api_client.get("/openapi.json").json()
    params = spec["paths"]["/api/v1/monitoring/summary"]["get"].get("parameters", [])
    assert any(p["name"] == "window_minutes" for p in params)

    body = _joined(api_client)
    assert "OBS_WINDOWS" in body
    assert "window_minutes=${" in body, "the window selector does not reach the API"


def test_audit_table_reads_fields_the_api_returns(api_client):
    """Resource and Status read `e.resource` and `e.status`, which this API has
    never returned -- both columns rendered empty on every row."""
    entries = api_client.get("/api/v1/audit?limit=1").json()["entries"]
    if entries:
        row = entries[0]
        assert "resource_type" in row and "outcome" in row
        assert "resource" not in row and "status" not in row

    body = _joined(api_client).replace(" ", "")
    assert "e.resource_type" in body and "e.outcome" in body
    # `e.resource` and `e.status` are not fields this API returns. Guard the
    # exact phantom accessors rather than any string containing them.
    for phantom in ("e.resource||", "e.resource)", "e.status?", "e.status||"):
        assert phantom not in body, f"phantom audit field is back: {phantom}"


def test_readiness_503_is_shown_as_a_state_not_a_transport_error(api_client):
    """``/health/ready`` returns 503 when the process is up but has no servable
    model. That is the probe working as designed -- a load balancer has to be
    able to act on it -- and the body carries the reason.

    The console sent it through the generic error path, so Runtime rendered
    "Unable to load data" over the one line a reader needs: *why* it is not
    ready. The client now accepts an explicitly named status as a state.
    """
    r = api_client.get("/health/ready")
    assert r.status_code in (200, 503)
    body = r.json()
    assert {"status", "checks", "detail"} <= set(body)
    if r.status_code == 503:
        assert body["status"] == "not_ready"
        assert body["detail"], "a 503 readiness answer carries no reason to show"

    src = re.sub(r"\s+", "", _joined(api_client))
    assert "getState(" in src, "the client cannot accept a non-2xx status as a state"
    assert "accept:[503]" in src, "the runtime page does not accept the readiness 503"
    # The escape hatch must stay narrow: anything not named still raises, so a
    # real 500 or an HTML proxy page cannot be mistaken for an answer.
    assert "throwe;" in src, "getState swallows every error, not just the named ones"
    assert "errorState(" in src, "the generic error path is gone"


# --------------------------------------------------------------------------- #
# The artifact registry and the gate's policy
# --------------------------------------------------------------------------- #
def _page_source(body: str, page: str) -> str:
    """One page object's source, from its registration to its closing brace."""
    start = body.index(f"PAGES.{page} =")
    return body[start : body.index("\n};", start)]


def test_registry_view_lists_every_kind_from_the_artifacts_api(api_client):
    """One view for every releasable thing, read from the API, with digests.

    A model version registered before digests existed is shown as pending,
    never hidden: hiding it would make the registry look complete when it is not.
    """
    body = _joined(api_client)
    assert '["registry","Artifact Registry"' in body
    page = _page_source(body, "registry")
    assert '"/api/v1/artifacts"' in page
    assert "digestCell(" in page
    start = body.index("function digestCell(")
    assert 'badge("pending"' in body[start : body.index("\n}", start)]

    listing = api_client.get("/api/v1/artifacts")
    assert listing.status_code == 200
    assert {"kinds", "pending", "artifacts"} <= set(listing.json())


def test_gates_page_reads_the_policy_the_gate_decides_under(api_client):
    """The thresholds shown are the policy in force, not a second copy of them.

    The page used to read the profile's approval block from /api/v1/config, so
    a registered policy would have been in force while the page showed the
    profile's numbers. Every decision also names the policy it was made under.
    """
    body = _joined(api_client)
    page = _page_source(body, "gates")
    assert '"/api/v1/policies"' in page
    assert "/api/v1/config" not in page
    assert "policyCell(d.policy)" in page

    active = api_client.get("/api/v1/policies").json()["active"]
    assert {"source", "name", "version", "digest", "thresholds"} <= set(active)


def test_every_decision_table_column_can_be_filtered(api_client):
    """The filter box matches only columns with a sort or text accessor.

    The gate-decision table had none, so typing in its filter hid every row.
    """
    page = _page_source(_joined(api_client), "gates")
    table = page[page.index('card("Gate decisions"') :]
    columns = re.findall(r'\{ label:"[^"]+",([^\n]*)', table)
    assert len(columns) == 8
    for column in columns:
        assert " sort:" in column or " text:" in column, column


# --------------------------------------------------------------------------- #
# Release control: hallmarks, routes and the audit chain (docs/hallmarks.md)
# --------------------------------------------------------------------------- #
def _function_source(body: str, signature: str) -> str:
    start = body.index(signature)
    return body[start : body.index("\n}", start)]


def test_release_pages_read_hallmarks_and_routes_from_the_api(api_client):
    """Both pages show what the API says, and act only through its endpoints."""
    body = _joined(api_client)
    assert "/static/js/pages/release.js" in api_client.get("/dashboard").text
    assert "/api/v1/hallmarks?" in _page_source(body, "hallmarks")
    detail = _function_source(body, "async function hallmarkDetail(")
    assert "/verify`" in detail and "v.serves" in detail and "signed_body" in detail
    actions = _function_source(body, "function wireHallmarkActions(")
    for verb in ("approve", "reject", "revoke"):
        assert f"/{verb}`" in actions, verb

    assert '"/api/v1/routes"' in _page_source(body, "routes")
    wire = _function_source(body, "function wireRouteActions(")
    for path in ("/promote`", "/rollback`", "/api/v1/invoke/", "/api/v1/resolve/"):
        assert path in wire, path

    assert api_client.get("/api/v1/routes").json() == {"count": 0, "routes": []}
    assert api_client.get("/api/v1/hallmarks").json() == {"count": 0, "hallmarks": []}


def test_prompt_hallmarks_and_routes_show_their_usage(api_client):
    """Cost per 1,000 calls, errors, invalid outputs, latency and TTFT per
    hallmark, read from the usage endpoints over a window the page can change
    (docs/gateway.md, Usage per hallmark)."""
    body = _joined(api_client)
    detail = _function_source(body, "async function hallmarkDetail(")
    assert "/usage?window=${win}`" in detail and "usageKpis(" in detail
    route = _function_source(body, "async function routeDetail(")
    assert "/usage?window=${win}`" in route and "usageTable(" in route
    shown = _function_source(body, "function usageKpis(") + _function_source(
        body, "function usageTable("
    )
    for figure in (
        "cost_per_1k_usd",
        "error_rate",
        "invalid_output_rate",
        "latency_p95_ms",
        "ttft_p95_ms",
        "shadow_calls",
    ):
        assert figure in shown, figure
    for page in ("hallmarks", "routes"):
        assert "wireUsageWindow()" in _page_source(body, page), page


def test_usage_shows_guardrails_and_the_routes_budget(api_client):
    """Phase 3 (docs/gateway.md, Policy): blocked and masked calls are shown
    apart from errors, a route shows its spend against the policy's budget, an
    answer says what was masked, and the Gates page shows the gateway section."""
    body = _joined(api_client)
    shown = _function_source(body, "function usageKpis(") + _function_source(
        body, "function usageTable("
    )
    for figure in ("blocked", "masked"):
        assert figure in shown, figure
    budget = _function_source(body, "function budgetNote(")
    for field in ("spent_usd", "max_usd", "period", "resets_at", "exhausted"):
        assert field in budget, field
    assert "budgetNote(d.budget)" in _function_source(body, "async function routeDetail(")
    assert "maskedNote(body.masked)" in _function_source(body, "function invokeResult(")
    assert "gatewayNote(active.gateway)" in _function_source(body, "function gatePolicyCard(")

    active = api_client.get("/api/v1/policies").json()["active"]
    assert active["gateway"]["budget"] == {"max_usd": None, "period": "day"}
    assert active["decision_digest"] == active["digest"]  # the profile's: no gateway section


def test_prompt_routes_show_the_release_controller(api_client):
    """Phase 3 (docs/gateway.md, The release controller): a prompt route shows
    the canary running on it -- its step and share, the calls the step has had
    against the calls a judgement needs, the SLOs it is held to -- and every
    run before it, and starts or stops a canary only through the API."""
    from assay.release import controller

    body = _joined(api_client)
    route = _function_source(body, "async function routeDetail(")
    assert "/canaries?limit=10`" in route and "controllerCard(r, res.c)" in route
    running = _function_source(body, "function canaryRunning(")
    for field in (
        "step_index",
        "min_calls_per_step",
        "step_ends_at",
        "waits_until",
        "baseline_id",
    ):
        assert field in running, field
    steps = _function_source(body, "function canaryStepsTable(")
    for figure in (
        "calls",
        "error_rate",
        "invalid_output_rate",
        "cost_per_1k_usd",
        "latency_p95_ms",
        "breaches",
    ):
        assert figure in steps, figure
    slo = _function_source(body, "function sloNote(")
    for rule in (
        "max_error_rate",
        "max_invalid_output_rate",
        "max_cost_per_1k_usd",
        "max_p95_latency_ms",
        "min_calls_per_step",
    ):
        assert rule in slo, rule
    wire = _function_source(body, "function wireRouteActions(")
    assert "/canary`" in wire and "/canary/cancel`" in wire
    # The card offers a run only where the controller would take one: it reads
    # the route's split, as the controller does.
    card = _function_source(body, "function controllerCard(")
    assert "route.traffic" in card and "data-canary-start" in card

    # Every status the controller writes, and every step outcome, has a colour.
    start = body.index("const CANARY_TONE")
    tones = body[start : body.index("};", body.index("const STEP_TONE"))]
    statuses = (
        controller.RUNNING,
        controller.SETTLED,
        controller.WITHDRAWN,
        controller.INCONCLUSIVE,
        controller.CANCELLED,
        controller.INTERRUPTED,
        controller.FAILED,
    )
    for name in (*statuses, "watching", "held", "broke", "too_few_calls", "stopped"):
        assert f"{name}:" in tones, name


def test_what_may_serve_is_read_from_hallmarks_not_the_registry_stage(api_client):
    """The release guard reads hallmarks; the registry stage is a compatibility view.

    Deciding deployability from the stage would offer a deploy the API refuses,
    and hide one it allows.
    """
    src = _joined(api_client)
    assert 'const deployable = stage === "Production"' not in src
    assert '["Staging","Production"].includes(v.stage)' not in src
    assert 'v.stage === "Production" && !serving' not in src
    assert "model.hallmark" in _function_source(src, "function buildLifecycle(")
    for step in ("async function stepApproval(", "async function stepDeploy("):
        assert "versionHallmarks(" in _function_source(src, step), step
    assert src.count("/api/v1/hallmarks?kind=model&status=valid") == 2  # the model pages


def test_the_audit_page_shows_whether_the_chain_holds(api_client):
    body = _joined(api_client)
    assert '"/api/v1/audit/verify"' in _page_source(body, "audit")
    report = api_client.get("/api/v1/audit/verify").json()
    assert {
        "ok",
        "events",
        "head_seq",
        "head_hash",
        "broken_seq",
        "reason",
        "unchained",
    } <= set(report)
